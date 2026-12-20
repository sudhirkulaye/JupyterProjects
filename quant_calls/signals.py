"""Assemble every signal for one review date and rank candidates. The weights come from the learning store
(learning/knowledge.json), which the monthly review updates; the program only ranks, Claude makes the calls."""
import json

import numpy as np
import pandas as pd

import config as C
import features as F
import nse_download as N

DEFAULT_WEIGHTS = {
    # first weights, from the 2026 backtest (ICs at 20-40 days for TRADE, 120 days for INVEST); see learning/notes.md
    "TRADE": {"tp_rev_13w": 1.0, "tp_rev_8w": 1.0, "eps_rev_13w": 0.5, "off_52w_high": 1.0, "neg_vol60": 0.7,
              "sma200_slope": 0.5, "brk_tp_chg_30d": 0.5, "result_reaction_30d": 0.7, "neg_to_resistance": 0.5, "pcr": 0.7, "deliv_20": 0.3},
    "INVEST": {"tp_rev_13w": 1.0, "eps_rev_13w": 1.0, "eps_rev_8w": 0.5, "off_52w_high": 1.0, "sma200_slope": 0.7,
               "neg_vol60": 0.5, "neg_to_resistance": 0.5, "pat_yoy": 0.3, "brk_tp_chg_90d": 0.5},
}


def knowledge():
    p = C.LEARN / "knowledge.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"weights": DEFAULT_WEIGHTS}


def _recent(events, datecol, valcol, d, days, how="mean", by="ticker"):
    w = events[(events[datecol] <= d) & (events[datecol] > d - pd.Timedelta(days=days))]
    return w.groupby(by)[valcol].agg(how)


def snapshot(d, px, tech, cw, ev, rdev, fund, uni, analysts):
    """All signals for every stock on review date d (the last trading day <= d)."""
    tp = F.panel(tech, [d]).drop(columns="date").set_index("ticker")
    c = cw[cw["date"] <= d]
    last = c["date"].max()
    cons = c[c["date"] == last].set_index("ticker").drop(columns="date").add_prefix("c_")
    s = tp.join(cons, how="left")
    s = s.join(uni.set_index("ticker")[["short_name", "is_fno", "is_nifty50", "is_nse200", "is_nse500", "is_bse500",
                                        "marketcap", "sector_name_display", "industry_name_display"]], how="left")
    s["neg_vol60"] = -s["vol60"]
    s["neg_to_resistance"] = -s["to_resistance"]
    for k in ("tp_rev_8w", "tp_rev_13w", "eps_rev_8w", "eps_rev_13w", "tp_upside", "fwd_pe", "n", "tp_disp"):
        s[k] = s.get("c_" + k)
    # broker events (all brokers, and MOSL/AMBIT separately with the analyst's score)
    e = ev.copy()
    s["brk_tp_chg_30d"] = _recent(e, "date", "tp_chg", d, 30)
    s["brk_tp_chg_90d"] = _recent(e, "date", "tp_chg", d, 90)
    s["brk_eps_rev_90d"] = _recent(e, "date", "eps_rev", d, 90)
    sc = analysts.set_index(["broker", "lead_analyst"])["score"] if len(analysts) else pd.Series(dtype=float)
    e["analyst_score"] = [sc.get((b, a), np.nan) for b, a in zip(e["broker"], e["lead_analyst"])]
    tgt = e[e["broker"].isin(C.TARGET_BROKERS) & (e["date"] <= d)].sort_values("date")
    lastb = tgt.groupby(["ticker", "broker"]).tail(1)
    for b in C.TARGET_BROKERS:
        x = lastb[lastb["broker"] == b].set_index("ticker")
        s[f"{b}_reco"] = x["reco"]
        s[f"{b}_tp"] = x["tp"]
        s[f"{b}_date"] = x["date"]
        s[f"{b}_analyst"] = x["lead_analyst"]
        s[f"{b}_analyst_score"] = x["analyst_score"]
        s[f"{b}_tp_chg"] = x["tp_chg"]
        s[f"{b}_eps_rev"] = x["eps_rev"]
        s[f"{b}_event"] = x["event"]
        s[f"{b}_analyst_change"] = x["analyst_change"]
    # results
    r = rdev[rdev["result_date"] <= d].sort_values("result_date").groupby("ticker").tail(1).set_index("ticker")
    s["last_result_date"] = r["result_date"]
    s["result_reaction"] = r["reaction"]
    s["result_reaction_30d"] = r["reaction"].where(r["result_date"] > d - pd.Timedelta(days=30))
    for k in ("sales_yoy", "pat_yoy", "opm_yoy", "sales_accel"):
        s[k] = r[k]
    # delivery and OI (when downloaded)
    dl = N.load("delivery", start=d - pd.Timedelta(days=120))
    if len(dl):
        dl = dl[dl["date"] <= d]
        piv = dl.pivot_table(index="date", columns="symbol", values="deliv_per")
        s["deliv_20"] = piv.tail(20).mean()
        s["deliv_chg"] = piv.tail(20).mean() - piv.tail(90).mean()
    fo = N.load("fo", start=d - pd.Timedelta(days=60))
    if len(fo):
        fo = fo[fo["date"] <= d]
        oi = fo.pivot_table(index="date", columns="symbol", values="fut_oi")
        s["oi_chg_20"] = oi.iloc[-1] / oi.iloc[-21] - 1 if len(oi) > 21 else np.nan
        pcr = fo[fo["date"] == fo["date"].max()].set_index("symbol")
        s["pcr"] = pcr["put_oi"] / pcr["call_oi"]
    sh = N.load_shareholding()
    if len(sh):
        m = uni.set_index("nse_code")["ticker"].to_dict()
        sh = sh[sh["submitted"].fillna(sh["qdate"] + pd.Timedelta(days=21)) <= d].copy()
        sh["ticker"] = sh["symbol"].map(m)
        sh = sh.dropna(subset=["ticker"]).sort_values(["ticker", "qdate"])
        sh["prom_chg"] = sh.groupby("ticker")["promoter"].diff()
        lastsh = sh.groupby("ticker").tail(1).set_index("ticker")
        s["promoter_pct"] = lastsh["promoter"]
        s["promoter_chg_q"] = lastsh["prom_chg"]
    s["review_date"] = d
    s["consensus_date"] = last
    return s


def rank(s, kind, weights=None, liq_min=20):
    w = (weights or knowledge().get("weights", DEFAULT_WEIGHTS))[kind]
    x = s[s["liq_cr"] >= liq_min].copy()
    parts = []
    for k, wt in w.items():
        if k in x.columns:
            parts.append(x[k].rank(pct=True) * wt)
    tot = sum(w[k] for k in w if k in x.columns)
    x["score"] = pd.concat(parts, axis=1).sum(axis=1, min_count=1) / tot
    x["coverage"] = pd.concat([x[k].notna() for k in w if k in x.columns], axis=1).mean(axis=1)
    x.loc[x["coverage"] < 0.6, "score"] = np.nan          # too many missing inputs: do not rank
    x["pct"] = x["score"].rank(pct=True)
    return x.sort_values("score", ascending=False)


def suitability(s, cl):
    """Which stocks quant signals can be trusted on: liquid, enough analysts, fresh consensus, few data flags."""
    recent = cl[cl["date"] >= cl["date"].max() - pd.Timedelta(weeks=13)]
    bad = recent[recent["flag"].str.contains("eps_jump|fy_relabel|price_mismatch|no_price", na=False)]
    nbad = bad.groupby("ticker")["date"].nunique()
    # Yahoo often freezes between result seasons; only a freeze that is still on now counts
    latest = cl[cl["date"] == cl["date"].max()].groupby("ticker")["same_weeks"].min()
    nbad = nbad.add((latest >= 8).astype(int) * 10, fill_value=0)
    out = pd.DataFrame(index=s.index)
    out["liq_cr"] = s["liq_cr"]
    out["analysts"] = s["n"]
    out["flags_13w"] = nbad.reindex(s.index).fillna(0)
    out["vol60"] = s["vol60"]
    out["suitable"] = (out["liq_cr"] >= 20) & (out["analysts"].fillna(0) >= 5) & (out["flags_13w"] <= 2)
    out["why_not"] = np.select(
        [out["liq_cr"] < 20, out["analysts"].fillna(0) < 5, out["flags_13w"] > 2],
        ["illiquid (<Rs20cr/day)", "fewer than 5 analysts", "consensus data stale or jumpy"], default="")
    return out
