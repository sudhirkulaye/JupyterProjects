"""Call book for qualitative calls: log, dated actions, marking to market, scorecard.

Same output files and core columns as quant_calls (so the master project reads both the same way), plus thesis
columns. Files in QualCalls\\calls:

call_log.csv        every call ever made (one row per call; never deleted). Written by the review.
actions.csv         dated actions on a call: INITIATE, ACCUMULATE, BOOK_PARTIAL, TP_REVISED, REVIEW, EXIT
current_calls.csv   Output 1: open calls (+ calls closed in the last 35 days), live return, review flags, action
call_scorecard.csv  Output 2: every call with outcome, return, NIFTY return, alpha, max gain/drawdown, lesson
scorecard_summary.csv  hit rate / return / alpha by type, conviction, thesis tag and analyst signal

Rules (agreed with Sudhir 2026-12-20)
- INVEST: SUCCESS when the day's high touches the target (own TP; at least +25 %) within 315 trading days.
  No price stop. A close 15 % or more below entry sets review_flag=REVIEW_15 (written thesis review; usually
  ACCUMULATE). FAIL when the review closes it as THESIS_BROKEN, or 315 trading days pass without the target
  (EXPIRED counts as a failure). Returns are always from the ORIGINAL call date and price; accumulate points are
  logged in actions.csv and an average-cost return is shown alongside.
- TRADE: yardstick +-12 % within 40 trading days with a 6 % stop (touch on high/low; a day touching both counts as
  the stop). Claude may close earlier with a reason (close_reason); the yardstick outcome is still recorded.
"""
import numpy as np
import pandas as pd

import qconfig as Q

LOG_COLS = ["call_id", "call_date", "symbol", "type", "direction", "entry_price", "target", "stop", "horizon_end",
            "conviction", "thesis_tags", "analyst_signal", "thesis", "my_eps_fy28", "cons_eps_fy28", "my_eps_fy29",
            "critical_factor", "kill_trigger", "catalyst", "status", "action_note", "closed_date", "closed_price",
            "close_reason",
            # long-runway tag and first-assessment anchors (kept when a call is rolled forward)
            "runway", "parent_call", "first_call_date", "first_entry_price", "first_target", "first_eps_fy28"]
ACT_COLS = ["call_id", "date", "action", "price", "new_target", "note"]
# every (re)assessment of my numbers, so each review can be compared with the first one and the last one
EST_COLS = ["call_id", "date", "event", "my_rev_fy28", "my_rev_fy29", "my_eps_fy28", "my_eps_fy29", "my_tp",
            "cons_eps_fy28", "note"]
RUNWAY_TAGS = ("LONG_RUNWAY", "CANDIDATE", "NO")


def load_est():
    p = Q.CALLS / "estimate_history.csv"
    if not p.exists():
        return pd.DataFrame(columns=EST_COLS)
    e = pd.read_csv(p, dtype={"call_id": str})
    e["date"] = pd.to_datetime(e["date"], errors="coerce")
    return e


def save_est(e):
    e[EST_COLS].sort_values(["call_id", "date"]).to_csv(Q.CALLS / "estimate_history.csv", index=False,
                                                       date_format="%Y-%m-%d")


def add_estimate(est, call_id, date, event, my_eps_fy28, my_eps_fy29, my_tp, my_rev_fy28=np.nan,
                 my_rev_fy29=np.nan, cons_eps_fy28=np.nan, note=""):
    """event: INITIATE / RESULTS / REVIEW / ROLL. Append-only; never overwrite an old row."""
    row = dict(call_id=call_id, date=pd.Timestamp(date), event=event, my_rev_fy28=my_rev_fy28,
               my_rev_fy29=my_rev_fy29, my_eps_fy28=my_eps_fy28, my_eps_fy29=my_eps_fy29, my_tp=my_tp,
               cons_eps_fy28=cons_eps_fy28, note=note)
    return pd.concat([est, pd.DataFrame([row])], ignore_index=True)


def roll_call(log, acts, call_id, date, price, new_target, note="", conviction=None):
    """A LONG_RUNWAY call that hit its target (or reached its horizon with the thesis on track) is closed for
    scoring and re-opened at today's price with a new 12-15 month target. The first call date, entry price,
    target and EPS are carried, so the whole holding period stays measurable from the first assessment."""
    old = log[log["call_id"] == call_id].iloc[0].to_dict()
    if old.get("runway") != "LONG_RUNWAY":
        raise ValueError(f"{call_id}: only LONG_RUNWAY calls are rolled; tag={old.get('runway')}")
    first = {}
    first["first_call_date"] = old["first_call_date"] if pd.notna(old.get("first_call_date")) else old["call_date"]
    first["first_entry_price"] = old["first_entry_price"] if pd.notna(old.get("first_entry_price")) else old["entry_price"]
    first["first_target"] = old["first_target"] if pd.notna(old.get("first_target")) else old["target"]
    first["first_eps_fy28"] = old["first_eps_fy28"] if pd.notna(old.get("first_eps_fy28")) else old["my_eps_fy28"]
    log.loc[log["call_id"] == call_id, ["closed_date", "closed_price", "close_reason"]] = \
        [pd.Timestamp(date), price, "ROLLED"]
    acts = add_action(acts, call_id, date, "ROLL", price, new_target, note)
    keep = {k: old.get(k) for k in ("thesis_tags", "analyst_signal", "thesis", "my_eps_fy28", "cons_eps_fy28",
                                    "my_eps_fy29", "critical_factor", "kill_trigger", "catalyst")}
    log, acts = new_call(log, acts, date, old["symbol"], "INVEST", old["direction"], price,
                         conviction or old["conviction"], keep.pop("thesis"), target=new_target,
                         action_note="Roll (long runway)", runway="LONG_RUNWAY", parent_call=call_id, **first, **keep)
    return log, acts


def load_log():
    p = Q.CALLS / "call_log.csv"
    if not p.exists():
        return pd.DataFrame(columns=LOG_COLS)
    d = pd.read_csv(p, dtype={"call_id": str})
    for c in ("call_date", "horizon_end", "closed_date"):
        d[c] = pd.to_datetime(d[c], errors="coerce")
    for c in LOG_COLS:
        if c not in d:
            d[c] = np.nan
    return d


def save_log(d):
    d[LOG_COLS].sort_values(["call_date", "call_id"]).to_csv(Q.CALLS / "call_log.csv", index=False,
                                                            date_format="%Y-%m-%d")


def load_actions():
    p = Q.CALLS / "actions.csv"
    if not p.exists():
        return pd.DataFrame(columns=ACT_COLS)
    a = pd.read_csv(p, dtype={"call_id": str})
    a["date"] = pd.to_datetime(a["date"], errors="coerce")
    return a


def save_actions(a):
    a[ACT_COLS].sort_values(["date", "call_id"]).to_csv(Q.CALLS / "actions.csv", index=False, date_format="%Y-%m-%d")


def new_call(log, acts, call_date, symbol, type_, direction, entry, conviction, thesis, target=None, stop=None,
             **kw):
    sgn = 1 if direction == "LONG" else -1
    if type_ == "TRADE":
        target = target or round(entry * (1 + sgn * Q.TRADE["target"]), 2)
        stop = stop or round(entry * (1 - sgn * Q.TRADE["stop"]), 2)
        days = Q.TRADE["max_days"]
    else:
        target = max(target or 0, round(entry * (1 + Q.INVEST["target"]), 2))
        stop = round(entry * (1 - Q.INVEST["review"]), 2)       # review level, not a stop
        days = Q.INVEST["max_days"]
    horizon = pd.Timestamp(call_date) + pd.tseries.offsets.BDay(days)
    cid = f"{pd.Timestamp(call_date):%Y%m}-Q{'T' if type_ == 'TRADE' else 'I'}{'L' if sgn == 1 else 'S'}-{symbol}"
    base, n = cid, 2
    while (log["call_id"] == cid).any():
        cid, n = f"{base}-{n}", n + 1
    kw.setdefault("first_call_date", pd.Timestamp(call_date))
    kw.setdefault("first_entry_price", entry)
    kw.setdefault("first_target", target)
    kw.setdefault("first_eps_fy28", kw.get("my_eps_fy28", np.nan))
    kw.setdefault("runway", "NO")
    row = dict(call_id=cid, call_date=pd.Timestamp(call_date), symbol=symbol, type=type_, direction=direction,
               entry_price=entry, target=target, stop=stop, horizon_end=horizon, conviction=conviction,
               thesis=thesis, status="NEW", action_note=kw.pop("action_note", "Initiate"))
    row.update({k: v for k, v in kw.items() if k in LOG_COLS})
    log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)
    acts = pd.concat([acts, pd.DataFrame([dict(call_id=cid, date=pd.Timestamp(call_date), action="INITIATE",
                                               price=entry, new_target=target, note="")])], ignore_index=True)
    return log, acts


def add_action(acts, call_id, date, action, price, new_target=np.nan, note=""):
    return pd.concat([acts, pd.DataFrame([dict(call_id=call_id, date=pd.Timestamp(date), action=action, price=price,
                                               new_target=new_target, note=note)])], ignore_index=True)


def score(log, acts, px, nifty, asof=None):
    c = px.pivot(index="date", columns="ticker", values="close").sort_index()
    h = px.pivot(index="date", columns="ticker", values="high").sort_index()
    l = px.pivot(index="date", columns="ticker", values="low").sort_index()
    asof = pd.Timestamp(asof) if asof is not None else c.index.max()
    nif = nifty.reindex(c.index).ffill()
    rows = []
    for r in log.itertuples(index=False):
        rec = r._asdict()
        sym, sgn = r.symbol, (1 if r.direction == "LONG" else -1)
        inv = r.type == "INVEST"
        max_days = Q.INVEST["max_days"] if inv else Q.TRADE["max_days"]
        if sym not in c.columns:
            rec.update(outcome="NO_PRICE")
            rows.append(rec)
            continue
        a = acts[acts["call_id"] == r.call_id].sort_values("date")
        tgt = float(r.target)
        tr = a[a["new_target"].notna() & (a["action"] == "TP_REVISED")]
        if len(tr):
            tgt = float(tr["new_target"].iloc[-1])
        win = c.index[(c.index > r.call_date) & (c.index <= asof)][:max_days]
        e = float(r.entry_price)
        cc, hh, ll = c.loc[win, sym], h.loc[win, sym], l.loc[win, sym]
        up = (hh >= tgt) if sgn == 1 else (ll <= tgt)
        t_up = up.idxmax() if up.any() else None
        if inv:
            t_dn = None
        else:
            dn = (ll <= r.stop) if sgn == 1 else (hh >= r.stop)
            t_dn = dn.idxmax() if dn.any() else None
        outcome, exit_date, exit_price = "OPEN", None, None
        manual = isinstance(r.close_reason, str) and r.close_reason and pd.notna(r.closed_date)
        if t_dn is not None and (t_up is None or t_dn <= t_up):
            outcome, exit_date, exit_price = "FAIL", t_dn, float(r.stop)
        elif t_up is not None:
            outcome, exit_date, exit_price = "SUCCESS", t_up, tgt
        elif manual:
            outcome = "FAIL" if r.close_reason in ("THESIS_BROKEN", "STOP") else "CLOSED"
            exit_date, exit_price = r.closed_date, float(r.closed_price)
        elif len(win) >= max_days:
            outcome, exit_date, exit_price = ("FAIL" if inv else "EXPIRED"), win[-1], float(cc.iloc[-1])
        if manual and outcome in ("SUCCESS", "FAIL") and exit_date is not None and pd.Timestamp(r.closed_date) < exit_date:
            # Claude closed it before the yardstick resolved: keep the manual close as the realised result
            outcome = "FAIL" if r.close_reason in ("THESIS_BROKEN", "STOP") else "CLOSED"
            exit_date, exit_price = r.closed_date, float(r.closed_price)
        last_date = exit_date if exit_date is not None else (win[-1] if len(win) else r.call_date)
        last_price = exit_price if exit_price is not None else (float(cc.iloc[-1]) if len(win) else e)
        seg = win[win <= last_date] if len(win) else win
        ret = sgn * (last_price / e - 1)
        nret = sgn * (nif.asof(last_date) / nif.asof(r.call_date) - 1)
        mg = (sgn * (hh.loc[seg] / e - 1)).max() if sgn == 1 else (sgn * (ll.loc[seg] / e - 1)).max()
        md = (sgn * (ll.loc[seg] / e - 1)).min() if sgn == 1 else (sgn * (hh.loc[seg] / e - 1)).min()
        acc = a[a["action"] == "ACCUMULATE"]
        avg_cost = np.mean([e] + list(acc["price"].astype(float))) if len(acc) else e
        review = ""
        if inv and outcome == "OPEN" and len(win) and float(cc.iloc[-1]) <= e * (1 - Q.INVEST["review"]):
            review = "REVIEW_15"
        rec.update(target=tgt, outcome=outcome, exit_date=exit_date, exit_price=exit_price, last_price=last_price,
                   return_pct=round(100 * ret, 2), avg_cost=round(avg_cost, 2),
                   return_avg_cost_pct=round(100 * sgn * (last_price / avg_cost - 1), 2),
                   nifty_return_pct=round(100 * nret, 2), alpha_pct=round(100 * (ret - nret), 2),
                   max_gain_pct=round(100 * mg, 2) if len(seg) else 0.0,
                   max_drawdown_pct=round(100 * md, 2) if len(seg) else 0.0, days_held=len(seg),
                   review_flag=review, n_accumulate=len(acc))
        rows.append(rec)
    sc = pd.DataFrame(rows)
    if len(sc) == 0:
        return sc, sc
    recent = sc["exit_date"].notna() & (pd.to_datetime(sc["exit_date"]) > asof - pd.Timedelta(days=35))
    cur = sc[(sc["outcome"] == "OPEN") | recent].copy()
    cur["status"] = np.where(cur["outcome"] == "OPEN",
                             np.where(cur["call_date"] > asof - pd.Timedelta(days=35), "NEW", "OPEN"), "CLOSED")
    return sc, cur


def summary(sc):
    if len(sc) == 0:
        return pd.DataFrame()
    done = ["SUCCESS", "FAIL", "EXPIRED", "CLOSED"]

    def block(name, g):
        n = g["outcome"].isin(done).sum()
        return dict(group=name, calls=len(g), closed=n, success=(g["outcome"] == "SUCCESS").sum(),
                    fail=(g["outcome"] == "FAIL").sum(), expired=(g["outcome"] == "EXPIRED").sum(),
                    hit_rate_pct=round(100 * (g["outcome"] == "SUCCESS").sum() / max(1, n), 1),
                    avg_return_pct=round(g["return_pct"].mean(), 2), avg_alpha_pct=round(g["alpha_pct"].mean(), 2))
    out = [block("ALL", sc)]
    for (t, dr), g in sc.groupby(["type", "direction"]):
        out.append(block(f"{t} {dr}", g))
    for cv, g in sc.groupby("conviction"):
        out.append(block(f"conviction {cv}", g))
    for col, lab in (("thesis_tags", "tag"), ("analyst_signal", "analyst")):
        tags = sc.assign(t=sc[col].fillna("").astype(str).str.split(";")).explode("t")
        tags["t"] = tags["t"].str.strip().str.split(":").str[0]
        for tg, g in tags[tags["t"] != ""].groupby("t"):
            out.append(block(f"{lab} {tg}", g))
    return pd.DataFrame(out)


def vs_first(cur, est):
    """First vs last vs now: my EPS/TP at the first assessment, at the latest review, and the change between them;
    return since the FIRST entry price (survives roll-forwards)."""
    cur = cur.copy()
    for c in ("runway", "first_call_date", "first_entry_price", "first_target", "first_eps_fy28"):
        if c not in cur:
            cur[c] = np.nan
    cur["first_call_date"] = cur["first_call_date"].fillna(cur["call_date"])
    cur["first_entry_price"] = cur["first_entry_price"].fillna(cur["entry_price"])
    cur["first_target"] = cur["first_target"].fillna(cur["target"])
    cur["first_eps_fy28"] = cur["first_eps_fy28"].fillna(cur["my_eps_fy28"])
    cur["return_since_first_pct"] = (100 * (cur["last_price"].astype(float) /
                                            cur["first_entry_price"].astype(float) - 1)).round(2)
    if est is not None and len(est):
        # a rolled call starts its own history with a ROLL row; its first_* anchors come from the parent
        e = est.sort_values("date")
        last = e.groupby("call_id").tail(1).set_index("call_id")
        n = e.groupby("call_id").size()
        cur["last_review_date"] = cur["call_id"].map(last["date"])
        cur["last_eps_fy28"] = cur["call_id"].map(last["my_eps_fy28"])
        cur["last_eps_fy29"] = cur["call_id"].map(last["my_eps_fy29"])
        cur["last_tp"] = cur["call_id"].map(last["my_tp"])
        cur["n_reviews"] = cur["call_id"].map(n).fillna(0).astype(int)
    else:
        for c in ("last_review_date", "last_eps_fy28", "last_eps_fy29", "last_tp"):
            cur[c] = np.nan
        cur["n_reviews"] = 0
    cur["last_eps_fy28"] = cur["last_eps_fy28"].fillna(cur["my_eps_fy28"])
    cur["last_tp"] = cur["last_tp"].fillna(cur["target"])
    cur["eps_fy28_vs_first_pct"] = (100 * (cur["last_eps_fy28"].astype(float) /
                                           cur["first_eps_fy28"].astype(float) - 1)).round(1)
    cur["tp_vs_first_pct"] = (100 * (cur["last_tp"].astype(float) / cur["first_target"].astype(float) - 1)).round(1)
    return cur


def write_outputs(sc, cur, est=None):
    cols1 = ["call_id", "call_date", "symbol", "type", "direction", "entry_price", "target", "stop", "horizon_end",
             "conviction", "runway", "thesis_tags", "analyst_signal", "thesis", "critical_factor", "kill_trigger",
             "catalyst", "my_eps_fy28", "cons_eps_fy28", "status", "action_note", "review_flag", "last_price",
             "return_pct", "avg_cost", "return_avg_cost_pct", "alpha_pct", "days_held",
             "first_call_date", "first_entry_price", "return_since_first_pct", "first_eps_fy28", "last_eps_fy28",
             "eps_fy28_vs_first_pct", "first_target", "last_tp", "tp_vs_first_pct", "last_review_date", "n_reviews"]
    if len(cur):
        cur = vs_first(cur, est)
    cols2 = ["call_id", "call_date", "symbol", "type", "direction", "entry_price", "target", "exit_date",
             "exit_price", "outcome", "return_pct", "return_avg_cost_pct", "nifty_return_pct", "alpha_pct",
             "max_gain_pct", "max_drawdown_pct", "days_held", "close_reason", "thesis_tags", "analyst_signal"]
    p = Q.CALLS / "call_scorecard.csv"
    if len(sc) == 0:
        pd.DataFrame(columns=cols1).to_csv(Q.CALLS / "current_calls.csv", index=False)
        pd.DataFrame(columns=cols2 + ["thesis_right", "lesson"]).to_csv(p, index=False)
        return
    keep = {}
    if p.exists():
        old = pd.read_csv(p)
        for c in ("thesis_right", "lesson"):
            if c in old:
                keep[c] = dict(zip(old["call_id"], old[c]))
    sc = sc.copy()
    for c in ("thesis_right", "lesson"):
        sc[c] = sc["call_id"].map(keep.get(c, {}))
    cur.reindex(columns=cols1).to_csv(Q.CALLS / "current_calls.csv", index=False, date_format="%Y-%m-%d")
    sc.reindex(columns=cols2 + ["thesis_right", "lesson"]).to_csv(p, index=False, date_format="%Y-%m-%d")
    summary(sc).to_csv(Q.CALLS / "scorecard_summary.csv", index=False)
