"""Analyst-by-name scorecard and coverage map.

Sudhir's rule: judge the ANALYST, not the broker tag. A few analysts read the story right (theme, company-specific
turn) irrespective of the stock price, above all when they disagree with consensus. When coverage moves to a new
analyst at the same broker, that is a fresh opinion: the old analyst's record does not transfer.

Three measures per lead analyst (all brokers in AnalystViewTracker, so MOSL/AMBIT analysts are compared with peers):

1. FORESIGHT (does consensus later move toward this analyst's EPS?):  for each report, the gap between the
   analyst's FY1/FY2 EPS and the Yahoo consensus for the same fiscal year that week; then the consensus change over
   the next 13 weeks (at least 8 weeks of data). lead = sign(gap) x change; hit = consensus moved the analyst's way.
   Reports with |gap| >= 5 % are CONTRARIAN and reported separately (the measure Sudhir cares most about).
2. ACCURACY (FY26 actual, peer-relative): FY26 EPS forecast in reports dated before 31 Mar 2026 vs the FY26 actual
   (median Y0 EPS in reports after FY26 closed). Error minus the median error of all brokers on that stock.
3. PRICE (secondary): quant_calls learning/analyst_scores.csv (signed 60-day excess return after the analyst's
   reports, shrunk by count).

Scores are shrunk toward zero by sample size (n / (n + 10)), so one lucky call does not make a star.
"""
import numpy as np
import pandas as pd

import data as D
import qconfig as Q

FY = lambda y: f"FY{int(y) % 100:02d}"


def _eps_by_fy(r):
    out = {}
    if not np.isfinite(r["fy0"]):
        return out
    for i in (1, 2):
        v = r.get(f"eps_y{i}")
        if v is not None and np.isfinite(v) and v > 0:
            out[FY(r["fy0"] + i)] = float(v)
    return out


def foresight(ev, cons):
    """One row per (report, fiscal year) with gap vs consensus and later consensus move."""
    c = cons[["ticker", "date", "fy", "eps", "flag", "relabel"]].copy()
    c = c[~c["flag"].fillna("").str.contains("eps_jump|fy_relabel|no_price")]
    c = c[c["eps"] > 0]
    groups = {k: g.sort_values("date").set_index("date")["eps"] for k, g in c.groupby(["ticker", "fy"])}
    rows = []
    for r in ev.itertuples(index=False):
        r = r._asdict()
        for fy, e_b in _eps_by_fy(r).items():
            s = groups.get((r["ticker"], fy))
            if s is None:
                continue
            # base = consensus ~3 weeks after the report, so the same results-season updates are already in it
            # (otherwise consensus "catching up" with this very report looks like foresight)
            b0 = r["date"] + pd.Timedelta(days=21)
            base = s[(s.index >= b0) & (s.index <= b0 + pd.Timedelta(days=14))]
            if base.empty:
                continue
            t0, e0 = base.index[0], base.iloc[0]
            fut = s[(s.index > t0) & (s.index <= t0 + pd.Timedelta(weeks=13))]
            if fut.empty or (fut.index[-1] - t0).days < 56:
                continue
            e1 = fut.iloc[-1]
            gap = e_b / e0 - 1
            chg = e1 / e0 - 1
            if abs(gap) > 1.0 or abs(chg) > 1.0:
                continue
            rows.append(dict(ticker=r["ticker"], broker=r["broker"], analyst=r["lead_analyst"], date=r["date"],
                             fy=fy, eps_analyst=e_b, eps_cons=e0, eps_cons_later=e1, gap=gap, cons_chg=chg,
                             lead=np.sign(gap) * chg, hit=float(np.sign(gap) == np.sign(chg)) if abs(chg) > 0.01
                             else np.nan, contrarian=abs(gap) >= 0.05))
    return pd.DataFrame(rows)


def accuracy_fy26(ev):
    a = ev[(ev["fy0"] == 2026) & (ev["eps_y0"] > 0)].groupby("ticker")["eps_y0"].median().rename("actual")
    f = ev[(ev["fy0"] == 2025) & (ev["eps_y1"] > 0) & (ev["date"] < "2026-03-31")].copy()
    f = f.merge(a, left_on="ticker", right_index=True)
    f["err"] = (f["eps_y1"] / f["actual"] - 1).abs()
    f = f[f["err"] < 1.0]
    f["peer_med"] = f.groupby("ticker")["err"].transform("median")
    f["n_peer"] = f.groupby("ticker")["broker"].transform("nunique")
    f = f[f["n_peer"] >= 2]
    f["rel_err"] = f["err"] - f["peer_med"]
    f["bias"] = f["eps_y1"] / f["actual"] - 1                  # + = analyst was too optimistic
    return f[["ticker", "broker", "lead_analyst", "date", "eps_y1", "actual", "err", "rel_err", "bias"]]


def shrink(x, n, k=10):
    return x * n / (n + k)


def normalise_names(ev):
    """Merge truncated spellings within a broker (e.g. 'Naveen Trived' -> 'Naveen Trivedi')."""
    ev = ev.copy()
    for b, g in ev.groupby("broker"):
        names = g["lead_analyst"].value_counts()
        alias = {}
        for a in names.index:
            for full in names.index:
                if a != full and full.startswith(a) and len(full) - len(a) <= 3 and names[full] >= names[a]:
                    alias[a] = full
        ev.loc[ev["broker"] == b, "lead_analyst"] = g["lead_analyst"].replace(alias)
    return ev


def scorecard(ev=None, write=True):
    ev = D.broker_events(fresh=False) if ev is None else ev
    ev = ev[ev["lead_analyst"].fillna("") != ""]
    ev = normalise_names(ev)
    fs = foresight(ev, D.consensus_by_fy())
    ac = accuracy_fy26(ev)

    g = fs.groupby(["broker", "analyst"])
    out = pd.DataFrame({"n_fore": g.size(), "lead_mean": g["lead"].mean(), "hit_fore": g["hit"].mean()})
    cg = fs[fs["contrarian"]].groupby(["broker", "analyst"])
    out = out.join(pd.DataFrame({"n_contra": cg.size(), "lead_contra": cg["lead"].mean(),
                                 "hit_contra": cg["hit"].mean(),
                                 "bull_contra_share": cg["gap"].apply(lambda s: (s > 0).mean())}), how="outer")
    ag = ac.groupby(["broker", "lead_analyst"])
    acc = pd.DataFrame({"n_acc": ag.size(), "rel_err": ag["rel_err"].mean(), "bias_fy26": ag["bias"].median()})
    acc.index.names = ["broker", "analyst"]
    out = out.join(acc, how="outer")

    qp = Q.QUANT_OUT / "learning" / "analyst_scores.csv"
    if qp.exists():
        q = pd.read_csv(qp).rename(columns={"lead_analyst": "analyst", "n": "n_price", "hit_shrunk": "price_hit",
                                            "mean_signed60": "price_ret60"})
        q = q.set_index(["broker", "analyst"])[["n_price", "price_hit", "price_ret60"]]
        out = out.join(q, how="left")

    cov = ev.sort_values("date").groupby(["broker", "lead_analyst"]).agg(
        stocks=("ticker", "nunique"), first=("date", "min"), last=("date", "max"))
    cov.index.names = ["broker", "analyst"]
    out = out.join(cov, how="left").reset_index()
    for c in ("n_fore", "n_contra", "n_acc", "n_price"):
        if c in out:
            out[c] = out[c].fillna(0).astype(int)
    # composite: foresight (contrarian counts double) + accuracy (lower relative error is better) + price (half)
    f1 = shrink(out["lead_mean"].fillna(0), out["n_fore"]) * 100
    f2 = shrink(out["lead_contra"].fillna(0), out["n_contra"], 5) * 100
    f3 = -shrink(out["rel_err"].fillna(0), out["n_acc"], 5) * 100
    f4 = shrink(out.get("price_ret60", pd.Series(0, index=out.index)).fillna(0), out.get("n_price", 0)) * 100
    out["story_score"] = (f1 + 2 * f2 + f3 + 0.5 * f4).round(2)
    out["tier"] = pd.cut(out["story_score"].rank(pct=True), [0, 0.2, 0.8, 1.0], labels=["weak", "average", "sharp"])
    out.loc[(out["n_fore"] + out["n_acc"]) < 5, "tier"] = np.nan          # too few to judge
    out = out.sort_values("story_score", ascending=False)

    covmap = coverage(ev)
    if write:
        out.to_csv(Q.ANALYSTS / "analyst_scorecard.csv", index=False, date_format="%Y-%m-%d", float_format="%.4f")
        fs.to_csv(Q.ANALYSTS / "foresight_detail.csv", index=False, date_format="%Y-%m-%d", float_format="%.4f")
        ac.to_csv(Q.ANALYSTS / "accuracy_fy26_detail.csv", index=False, date_format="%Y-%m-%d", float_format="%.4f")
        covmap.to_csv(Q.ANALYSTS / "coverage.csv", index=False, date_format="%Y-%m-%d")
    return out, covmap


def coverage(ev):
    """Current lead analyst per stock and broker, since when, and who covered it before."""
    ev = normalise_names(ev[ev["lead_analyst"].fillna("") != ""])
    rows = []
    for (t, b), g in ev.sort_values("date").groupby(["ticker", "broker"]):
        g = g[g["lead_analyst"].fillna("") != ""]
        if g.empty:
            continue
        cur = g["lead_analyst"].iloc[-1]
        same = g[g["lead_analyst"] == cur]
        prev = g[g["lead_analyst"] != cur]
        since = same["date"].min()
        if len(prev):
            later = g[g["date"] > prev["date"].max()]
            since = later["date"].min()
        rows.append(dict(ticker=t, broker=b, analyst=cur, since=since, last_report=g["date"].iloc[-1],
                         reco=g["reco"].iloc[-1], tp=g["tp"].iloc[-1],
                         previous_analyst=prev["lead_analyst"].iloc[-1] if len(prev) else "",
                         changed=bool(len(prev))))
    return pd.DataFrame(rows)
