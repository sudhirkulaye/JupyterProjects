"""Call book: the log of every call, its scoring against prices, and the two outputs.

calls/call_log.csv        every call ever made (written by the monthly review; one row per call; never deleted)
calls/current_calls.csv   Output 1: open calls (+ calls to exit this month), with live return and action
calls/call_scorecard.csv  Output 2: every call with its outcome, return, NIFTY return, alpha, max gain/drawdown
calls/scorecard_summary.csv  hit rate, average return and alpha by type/direction, conviction and signal tag

Rules (agreed 2026-12-20): TRADE succeeds at +-12 % within 40 trading days, fails at a 6 % stop, else EXPIRED.
INVEST succeeds at +25 % within 15 months (ideal 12), fails at -15 % or a thesis break (status THESIS_BROKEN set
by the review). Touch is judged on the day's high/low; a day touching both counts as the stop.
"""
import numpy as np
import pandas as pd

import config as C

LOG_COLS = ["call_id", "call_date", "symbol", "type", "direction", "entry_price", "target", "stop", "horizon_end",
            "conviction", "signals", "rationale", "status", "action_note", "closed_date", "closed_price",
            "close_reason"]


def load_log():
    p = C.CALLS / "call_log.csv"
    if not p.exists():
        return pd.DataFrame(columns=LOG_COLS)
    d = pd.read_csv(p, dtype={"call_id": str})
    for c in ("call_date", "horizon_end", "closed_date"):
        d[c] = pd.to_datetime(d[c], errors="coerce")
    return d


def save_log(d):
    d = d[LOG_COLS].sort_values(["call_date", "call_id"])
    d.to_csv(C.CALLS / "call_log.csv", index=False, date_format="%Y-%m-%d")


def new_call(log, call_date, symbol, type_, direction, entry, conviction, signals, rationale, target=None, stop=None,
             note=""):
    r = C.TRADE if type_ == "TRADE" else C.INVEST
    sgn = 1 if direction == "LONG" else -1
    target = target or round(entry * (1 + sgn * r["target"]), 2)
    stop = stop or round(entry * (1 - sgn * r["stop"]), 2)
    days = r["max_days"]
    horizon = pd.Timestamp(call_date) + pd.tseries.offsets.BDay(days)
    n = len(log) + 1
    cid = f"{pd.Timestamp(call_date):%Y%m}-{'T' if type_ == 'TRADE' else 'I'}{'L' if sgn == 1 else 'S'}-{symbol}"
    row = dict(call_id=cid, call_date=pd.Timestamp(call_date), symbol=symbol, type=type_, direction=direction,
               entry_price=entry, target=target, stop=stop, horizon_end=horizon, conviction=conviction,
               signals=signals, rationale=rationale, status="NEW", action_note=note)
    return pd.concat([log, pd.DataFrame([row])], ignore_index=True)


def score(log, px, nifty, asof=None):
    """Mark every call to market. Returns (scorecard, current)."""
    c = px.pivot(index="date", columns="ticker", values="close").sort_index()
    h = px.pivot(index="date", columns="ticker", values="high").sort_index()
    l = px.pivot(index="date", columns="ticker", values="low").sort_index()
    asof = pd.Timestamp(asof) if asof is not None else c.index.max()
    nif = nifty.reindex(c.index).ffill()
    rows = []
    for r in log.itertuples(index=False):
        rec = r._asdict()
        sym, sgn = r.symbol, (1 if r.direction == "LONG" else -1)
        rule = C.TRADE if r.type == "TRADE" else C.INVEST
        if sym not in c.columns:
            rec.update(outcome="NO_PRICE")
            rows.append(rec)
            continue
        win = c.index[(c.index > r.call_date) & (c.index <= asof)]
        win = win[:rule["max_days"]]
        e = float(r.entry_price)
        cc, hh, ll = c.loc[win, sym], h.loc[win, sym], l.loc[win, sym]
        up = (hh >= r.target) if sgn == 1 else (ll <= r.target)
        dn = (ll <= r.stop) if sgn == 1 else (hh >= r.stop)
        t_up = up.idxmax() if up.any() else None
        t_dn = dn.idxmax() if dn.any() else None
        outcome, exit_date, exit_price = "OPEN", None, None
        if t_dn is not None and (t_up is None or t_dn <= t_up):
            outcome, exit_date, exit_price = "FAIL", t_dn, float(r.stop)
        elif t_up is not None:
            outcome, exit_date, exit_price = "SUCCESS", t_up, float(r.target)
        elif isinstance(r.close_reason, str) and r.close_reason:
            outcome = "FAIL" if r.close_reason == "THESIS_BROKEN" else "CLOSED"
            exit_date, exit_price = r.closed_date, float(r.closed_price)
        elif len(win) >= rule["max_days"]:
            outcome, exit_date, exit_price = "EXPIRED", win[-1], float(cc.iloc[-1])
        last_date = exit_date if exit_date is not None else (win[-1] if len(win) else r.call_date)
        last_price = exit_price if exit_price is not None else (float(cc.iloc[-1]) if len(win) else e)
        seg = win[win <= last_date] if len(win) else win
        ret = sgn * (last_price / e - 1)
        n0 = nif.asof(r.call_date)
        n1 = nif.asof(last_date)
        nret = sgn * (n1 / n0 - 1)
        mg = (sgn * (hh.loc[seg] / e - 1)).max() if sgn == 1 else (sgn * (ll.loc[seg] / e - 1)).max()
        md = (sgn * (ll.loc[seg] / e - 1)).min() if sgn == 1 else (sgn * (hh.loc[seg] / e - 1)).min()
        rec.update(outcome=outcome, exit_date=exit_date, exit_price=exit_price, last_price=last_price,
                   return_pct=round(100 * ret, 2), nifty_return_pct=round(100 * nret, 2),
                   alpha_pct=round(100 * (ret - nret), 2),
                   max_gain_pct=round(100 * mg, 2) if len(seg) else 0.0,
                   max_drawdown_pct=round(100 * md, 2) if len(seg) else 0.0,
                   days_held=len(seg))
        rows.append(rec)
    sc = pd.DataFrame(rows)
    if len(sc) == 0:
        return sc, sc
    cur = sc[(sc["outcome"] == "OPEN") | (sc["exit_date"].notna() & (sc["exit_date"] > asof - pd.Timedelta(days=35)))].copy()
    cur["status"] = np.where(cur["outcome"] == "OPEN", np.where(cur["call_date"] > asof - pd.Timedelta(days=35),
                                                                "NEW", "OPEN"), "EXIT_NOW")
    cur.loc[cur["outcome"] == "SUCCESS", "action_note"] = "Target reached: book the gain (early success)."
    cur.loc[cur["outcome"] == "FAIL", "action_note"] = "Stop hit or thesis broken: exit."
    cur.loc[cur["outcome"] == "EXPIRED", "action_note"] = "Horizon over without target or stop: exit."
    return sc, cur


def summary(sc):
    if len(sc) == 0:
        return pd.DataFrame()
    closed = sc[sc["outcome"].isin(["SUCCESS", "FAIL", "EXPIRED", "CLOSED"])]
    out = []

    def block(name, g):
        return dict(group=name, calls=len(g), closed=g["outcome"].isin(["SUCCESS", "FAIL", "EXPIRED", "CLOSED"]).sum(),
                    success=(g["outcome"] == "SUCCESS").sum(), fail=(g["outcome"] == "FAIL").sum(),
                    expired=(g["outcome"] == "EXPIRED").sum(),
                    hit_rate_pct=round(100 * (g["outcome"] == "SUCCESS").sum() / max(1, g["outcome"].isin(
                        ["SUCCESS", "FAIL", "EXPIRED", "CLOSED"]).sum()), 1),
                    avg_return_pct=round(g["return_pct"].mean(), 2), avg_alpha_pct=round(g["alpha_pct"].mean(), 2))
    out.append(block("ALL", sc))
    for (t, dr), g in sc.groupby(["type", "direction"]):
        out.append(block(f"{t} {dr}", g))
    for cv, g in sc.groupby("conviction"):
        out.append(block(f"conviction {cv}", g))
    tags = sc.assign(tag=sc["signals"].fillna("").str.split(";")).explode("tag")
    tags["tag"] = tags["tag"].str.strip().str.split(":").str[0]
    for tg, g in tags[tags["tag"] != ""].groupby("tag"):
        out.append(block(f"signal {tg}", g))
    return pd.DataFrame(out)


def write_outputs(sc, cur):
    cols1 = ["call_id", "call_date", "symbol", "type", "direction", "entry_price", "target", "stop", "horizon_end",
             "conviction", "signals", "rationale", "status", "action_note", "last_price", "return_pct",
             "alpha_pct", "days_held"]
    cols2 = ["call_id", "call_date", "symbol", "type", "direction", "entry_price", "exit_date", "exit_price",
             "outcome", "return_pct", "nifty_return_pct", "alpha_pct", "max_gain_pct", "max_drawdown_pct",
             "days_held", "close_reason", "signals"]
    if len(sc) == 0:
        pd.DataFrame(columns=cols1).to_csv(C.CALLS / "current_calls.csv", index=False)
        pd.DataFrame(columns=cols2 + ["lesson"]).to_csv(C.CALLS / "call_scorecard.csv", index=False)
        return
    lessons = {}
    p = C.CALLS / "call_scorecard.csv"
    if p.exists():
        old = pd.read_csv(p)
        if "lesson" in old.columns:
            lessons = dict(zip(old["call_id"], old["lesson"]))
    sc = sc.copy()
    sc["lesson"] = sc["call_id"].map(lessons)
    cur[cols1].to_csv(C.CALLS / "current_calls.csv", index=False, date_format="%Y-%m-%d")
    sc[cols2 + ["lesson"]].to_csv(p, index=False, date_format="%Y-%m-%d")
    summary(sc).to_csv(C.CALLS / "scorecard_summary.csv", index=False)
