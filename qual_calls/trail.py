"""Analyst estimate trails and direction accuracy: what the Critical Factors & Thesis project does not track.

That project writes CF rows (Ambit/MOSL Emails) and one merged story per broker (ConsolidatedView X/Y). By design X/Y
carry no numbers, no target and no analyst name, and they merge across analyst changes. This module adds, by analyst:

1. estimate_trail.csv   every report: FY+1/FY+2 revenue, EBITDA margin, EPS; revision vs the same broker's previous
                        report; gap vs consensus revenue/EPS that week; analyst change flag.
2. direction_fy26.csv   per analyst: did the analyst's FY26 EPS / revenue revisions move toward the eventual actual?
                        (first vs last estimate before results; hit = sign(last-first) == sign(actual-first)),
                        plus final bias vs actual. "At least the direction right" (Sudhir, 25 Dec 2026).
3. insight_by_analyst.csv  every Insight stock row tagged with the lead analyst covering it that day, so a broker's
                        story can be read analyst by analyst (a new analyst's view is a fresh opinion).
"""
import numpy as np
import pandas as pd

import analysts as A
import data as D
import qconfig as Q

OUT = Q.OUT / "analysts"
FY = lambda y: f"FY{int(y) % 100:02d}"


def _cons_lookup(cons):
    c = cons[(cons["eps"] > 0)].sort_values("date").copy()
    c["flag"] = c["flag"].fillna("")
    c = c[~c["flag"].str.contains("eps_jump|fy_relabel|no_price")]      # same exclusions as analysts.foresight
    return {k: g.set_index("date")[["eps", "rev", "flag"]] for k, g in c.groupby(["ticker", "fy"])}


def estimate_trail(ev, cons):
    ev = ev.sort_values(["ticker", "broker", "date"]).copy()
    look = _cons_lookup(cons)
    rows = []
    for r in ev.itertuples(index=False):
        if not np.isfinite(r.fy0):
            continue
        fy1 = FY(r.fy0 + 1)
        s = look.get((r.ticker, fy1))
        ce = cr = np.nan
        cf = ""
        if s is not None:
            prior = s[s.index <= r.date + pd.Timedelta(days=3)]
            if len(prior) and (r.date - prior.index[-1]).days <= 21:
                ce, cr, cf = prior.iloc[-1]["eps"], prior.iloc[-1]["rev"], prior.iloc[-1]["flag"]
        rows.append(dict(ticker=r.ticker, broker=r.broker, analyst=r.lead_analyst, date=r.date,
                         analyst_change=bool(r.analyst_change), reco=r.reco, fy1=fy1,
                         rev_fy1=r.rev_y1, mgn_fy1=r.mgn_y1, eps_fy1=r.eps_y1,
                         rev_fy2=r.rev_y2, mgn_fy2=r.mgn_y2, eps_fy2=r.eps_y2,
                         rev_rev_pct=r.rev_rev * 100 if pd.notna(r.rev_rev) else np.nan,
                         eps_rev_pct=r.eps_rev * 100 if pd.notna(r.eps_rev) else np.nan,
                         cons_eps_fy1=ce, eps_vs_cons_pct=(r.eps_y1 / ce - 1) * 100 if ce and ce > 0 else np.nan,
                         cons_flag=cf,   # 'stale' = Yahoo consensus not refreshed for weeks: treat the gap with care
                         cons_rev_fy1=cr, rev_vs_cons_pct=(r.rev_y1 / cr - 1) * 100 if cr and cr > 0 else np.nan))
    t = pd.DataFrame(rows)
    # margin change vs the same broker's previous report, in basis points
    t["mgn_chg_bp"] = t.groupby(["ticker", "broker"])["mgn_fy1"].diff() * 1e4
    same_fy = t.groupby(["ticker", "broker"])["fy1"].shift() == t["fy1"]
    t.loc[~same_fy, "mgn_chg_bp"] = np.nan
    return t


def direction_fy26(ev):
    """FY26 estimates made before results (fy0 2025 -> y1, fy0 2024 -> y2), first vs last vs actual."""
    act = ev[ev["fy0"] == 2026].groupby("ticker")[["eps_y0", "rev_y0"]].median()
    f = pd.concat([ev[ev["fy0"] == 2025].assign(eps=lambda d: d["eps_y1"], rev=lambda d: d["rev_y1"]),
                   ev[ev["fy0"] == 2024].assign(eps=lambda d: d["eps_y2"], rev=lambda d: d["rev_y2"])])
    f = f[f["date"] < "2026-05-31"].sort_values("date")
    rows = []
    for (t, b, a), g in f.groupby(["ticker", "broker", "lead_analyst"]):
        if t not in act.index or len(g) < 2:
            continue
        for m, col in (("eps", "eps_y0"), ("rev", "rev_y0")):
            x = g[m].dropna()
            x = x[x > 0]
            av = act.loc[t, col]
            if len(x) < 2 or not (np.isfinite(av) and av > 0):
                continue
            first, last = x.iloc[0], x.iloc[-1]
            if abs(last / first - 1) < 0.01 or abs(av / first - 1) < 0.01 or abs(av / first - 1) > 1:
                continue
            rows.append(dict(ticker=t, broker=b, analyst=a, metric=m, n_reports=len(x), first=first, last=last,
                             actual=av, hit=float(np.sign(last - first) == np.sign(av - first)),
                             final_bias_pct=(last / av - 1) * 100))
    d = pd.DataFrame(rows)
    if d.empty:
        return d, d
    g = d.groupby(["broker", "analyst", "metric"])
    s = pd.DataFrame({"n": g.size(), "dir_hit": g["hit"].mean(), "median_bias_pct": g["final_bias_pct"].median()})
    s = s.unstack("metric")
    s.columns = [f"{a}_{m}" for a, m in s.columns]
    for m in ("eps", "rev"):
        if f"dir_hit_{m}" in s:
            n = s[f"n_{m}"].fillna(0)
            s[f"dir_score_{m}"] = A.shrink(s[f"dir_hit_{m}"] - 0.5, n)   # 0 = coin toss; shrunk by sample size
    return d, s.reset_index()


def insight_by_analyst(ev, ins=None):
    ins = D.load_insight() if ins is None else ins
    st = ins[ins["kind"] == "STOCK"][["broker", "ticker", "date", "row", "theme"]].sort_values("date")
    e = ev[["broker", "ticker", "date", "lead_analyst"]].dropna().sort_values("date")
    e["date_e"] = e["date"]
    m = pd.merge_asof(st, e, on="date", by=["broker", "ticker"], direction="backward",
                      tolerance=pd.Timedelta(days=200))
    # a report dated a day or two after the email (same note) wins when nothing earlier exists
    miss = m["lead_analyst"].isna()
    if miss.any():
        f = pd.merge_asof(st[miss.values], e, on="date", by=["broker", "ticker"], direction="forward",
                          tolerance=pd.Timedelta(days=5))
        m.loc[miss, ["lead_analyst", "date_e"]] = f[["lead_analyst", "date_e"]].values
    m = m.sort_values(["broker", "ticker", "date", "row"])
    prev = m.groupby(["broker", "ticker"])["lead_analyst"].shift()
    m["analyst_changed"] = prev.notna() & m["lead_analyst"].notna() & (prev != m["lead_analyst"])
    m["theme"] = m["theme"].astype(str).str[:220]
    return m.rename(columns={"lead_analyst": "analyst", "date_e": "tracker_report_date"})


def run(ev=None, write=True):
    ev = D.broker_events(fresh=False) if ev is None else ev
    ev = A.normalise_names(ev[ev["lead_analyst"].fillna("") != ""])
    t = estimate_trail(ev, D.consensus_by_fy())
    d, s = direction_fy26(ev)
    ib = insight_by_analyst(ev)
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        t.round(4).to_csv(OUT / "estimate_trail.csv", index=False, date_format="%Y-%m-%d")
        d.round(4).to_csv(OUT / "direction_fy26_detail.csv", index=False)
        s.round(3).to_csv(OUT / "direction_fy26.csv", index=False)
        ib.to_csv(OUT / "insight_by_analyst.csv", index=False, date_format="%Y-%m-%d")
    return t, d, s, ib


def show(ticker):
    """Quick read for a thesis pack: the trail by broker and analyst for one ticker."""
    t = pd.read_csv(OUT / "estimate_trail.csv", parse_dates=["date"])
    cols = ["date", "broker", "analyst", "reco", "fy1", "rev_fy1", "mgn_fy1", "eps_fy1", "eps_fy2", "eps_rev_pct",
            "mgn_chg_bp", "eps_vs_cons_pct", "cons_flag", "analyst_change"]
    return t[t["ticker"] == ticker][cols].sort_values(["broker", "date"])
