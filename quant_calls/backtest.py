"""Backtests of every signal family on the history we have. Writes CSVs to QuantCalls\\backtest and returns
summary tables. Forward windows overlap from week to week, so t-stats are optimistic: read them as rankings,
not as significance."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config as C
import features as F


def ic_table(p, signals, targets, min_n=30):
    """Per-date Spearman IC of each signal vs each target, then mean, t, hit share."""
    rows = []
    for s in signals:
        for t in targets:
            ics = []
            for d, g in p.groupby("date"):
                g = g[[s, t]].dropna()
                if len(g) >= min_n and g[s].nunique() > 3:
                    ics.append(spearmanr(g[s], g[t])[0])
            ics = np.array([x for x in ics if np.isfinite(x)])
            if len(ics) >= 4:
                rows.append(dict(signal=s, target=t, dates=len(ics), mean_ic=ics.mean(),
                                 t=ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics))) if ics.std() > 0 else np.nan,
                                 pos_share=(ics > 0).mean()))
    return pd.DataFrame(rows)


def quintiles(p, s, cols, q=5):
    """Average of outcome columns per signal quintile (quintiles formed within each date)."""
    d = p.dropna(subset=[s]).copy()
    d["q"] = d.groupby("date")[s].transform(lambda x: pd.qcut(x.rank(method="first"), q, labels=False) + 1
                                             if x.notna().sum() >= q * 3 else np.nan)
    agg = d.groupby("q")[cols].mean()
    agg["n"] = d.groupby("q").size()
    agg.insert(0, "signal", s)
    return agg.reset_index()


def hit(series):
    s = series.dropna()
    return pd.Series({"n": len(s), "success": (s == 1).mean() if len(s) else np.nan,
                      "stopped": (s == -1).mean() if len(s) else np.nan,
                      "expired": (s == 0).mean() if len(s) else np.nan})


def consensus_backtest(cw, tech, fwd, outcomes, uni):
    dates = sorted(cw["date"].unique())
    tp = F.panel({**tech, **fwd}, dates)
    p = cw.merge(tp, on=["date", "ticker"], how="left").merge(outcomes, on=["date", "ticker"], how="left")
    p = p.merge(uni[["ticker", "is_fno", "is_nse200", "marketcap"]], on="ticker", how="left")
    p["rel_pe"] = p["fwd_pe"].where(p["fwd_pe"] > 0) / p.groupby("date")["fwd_pe"].transform(
        lambda x: x[x > 0].median())
    sig = ["tp_upside", "tp_rev_1w", "tp_rev_4w", "tp_rev_8w", "tp_rev_13w", "eps_rev_1w", "eps_rev_4w",
           "eps_rev_8w", "eps_rev_13w", "rev_rev_4w", "rev_rev_13w", "n_chg_13w", "tp_disp", "rel_pe"]
    tgt = ["xs_20", "xs_40", "xs_60", "xs_120"]
    ic = ic_table(p, sig, tgt)
    qs = pd.concat([quintiles(p, s, ["xs_20", "xs_40", "xs_120", "trade_long", "trade_short"]) for s in sig])
    return p, ic, qs


def technical_backtest(tech, fwd, outcomes, uni, start="2024-01-05", liq_min=20):
    c = tech["ret_5"]
    dates = [d for d in c.index[c.index >= pd.Timestamp(start)] if d.weekday() == 4]
    p = F.panel({**tech, **fwd}, dates)
    p = p[p["liq_cr"] >= liq_min]
    p = p.merge(outcomes, on=["date", "ticker"], how="left")
    sig = ["ret_20", "ret_60", "ret_120", "ret_250", "dist_sma50", "dist_sma200", "ema20_50", "golden",
           "sma200_slope", "off_52w_high", "breakout55", "breakdown55", "rsi14", "atr_pct", "boll_b",
           "boll_width", "boll_squeeze", "vol_ratio", "vol60", "rs_60", "rs_120", "to_resistance", "to_support",
           "up_vol_share"]
    ic = ic_table(p, sig, ["xs_20", "xs_40", "xs_120"], min_n=50)
    qs = pd.concat([quintiles(p, s, ["xs_20", "xs_40", "xs_120", "trade_long", "trade_short"]) for s in sig
                    if p[s].nunique() > 5])
    return p, ic, qs


def broker_backtest(ev, fwd, nifty):
    """Event study: excess return after each broker report (entry next day close)."""
    dates = sorted(ev["date"].unique())
    fp = F.panel(fwd, dates)
    # report date may be a holiday: panel() ffills to the last trading day <= date, entry is the day after
    e = ev.merge(fp, on=["date", "ticker"], how="left")
    e["tp_bucket"] = pd.cut(e["tp_chg"], [-1, -0.10, -0.03, 0.03, 0.10, 5],
                            labels=["TP<-10%", "TP-10..-3%", "TP flat", "TP+3..10%", "TP>+10%"])
    e["eps_bucket"] = pd.cut(e["eps_rev"], [-1, -0.08, -0.02, 0.02, 0.08, 5],
                             labels=["EPS<-8%", "EPS-8..-2%", "EPS flat", "EPS+2..8%", "EPS>+8%"])
    e["upside_bucket"] = pd.cut(e["upside"], [-5, -0.05, 0.10, 0.25, 0.40, 50],
                                labels=["<-5%", "-5..10%", "10..25%", "25..40%", ">40%"])
    cols = ["xs_20", "xs_40", "xs_60", "xs_120", "xs_250"]
    out = {}
    for key in ("event", "tp_bucket", "eps_bucket", "upside_bucket", "analyst_change", "reco"):
        g = e.groupby(["broker", key], observed=True)[cols].agg(["mean", "count"])
        g.columns = [f"{a}_{b}" for a, b in g.columns]
        out[key] = g.reset_index()
    return e, out


def analyst_scores(e, k=8):
    """Per broker + lead analyst: did the direction of their TP/EPS changes predict the next 60-day excess return?
    signed = sign(TP change, else EPS change, else rating change) x xs_60. Score is shrunk toward zero by k
    pseudo-observations so a few lucky calls do not dominate."""
    d = e.copy()
    dirn = np.sign(d["tp_chg"].fillna(0))
    dirn = dirn.where(dirn != 0, np.sign(d["eps_rev"].fillna(0)))
    dirn = dirn.where(dirn != 0, np.sign(d["reco_chg"].fillna(0)))
    d["dir"] = dirn
    d = d[(d["dir"] != 0) & d["xs_60"].notna() & (d["lead_analyst"] != "")]
    d["signed60"] = d["dir"] * d["xs_60"]
    d["signed20"] = d["dir"] * d["xs_20"]
    d["right"] = (d["signed60"] > 0).astype(float)
    g = d.groupby(["broker", "lead_analyst"]).agg(n=("signed60", "size"), mean_signed60=("signed60", "mean"),
                                                  mean_signed20=("signed20", "mean"), hit=("right", "mean"),
                                                  stocks=("ticker", "nunique"),
                                                  first=("date", "min"), last=("date", "max")).reset_index()
    g["score"] = g["mean_signed60"] * g["n"] / (g["n"] + k)
    g["hit_shrunk"] = (g["hit"] * g["n"] + 0.5 * k) / (g["n"] + k)
    return g.sort_values("score", ascending=False)


def results_backtest(rd, fund, px, nifty):
    """Post-result drift: reaction on result day (close t+1 vs t-1, excess of NIFTY) and the quarter's growth,
    versus excess return from t+2 over 20/40/60 days."""
    c = F.wide(px, "close").ffill(limit=5)
    nif = nifty.reindex(c.index).ffill()
    idx = c.index
    fq = fund.copy()
    rows = []
    for r in rd.itertuples():
        if r.ticker not in c.columns:
            continue
        i = idx.searchsorted(r.result_date)
        if i < 1 or i + 2 >= len(idx):
            continue
        p0, p1 = c[r.ticker].iloc[i - 1], c[r.ticker].iloc[min(i + 1, len(idx) - 1)]
        n0, n1 = nif.iloc[i - 1], nif.iloc[min(i + 1, len(idx) - 1)]
        if not (np.isfinite(p0) and np.isfinite(p1)):
            continue
        rec = dict(ticker=r.ticker, quarter=r.quarter, result_date=r.result_date,
                   reaction=p1 / p0 - n1 / n0)
        e = c[r.ticker].iloc[i + 1]
        ne = nif.iloc[i + 1]
        for n in (20, 40, 60):
            j = i + 1 + n
            if j < len(idx):
                rec[f"post_xs_{n}"] = c[r.ticker].iloc[j] / e - nif.iloc[j] / ne
        rows.append(rec)
    d = pd.DataFrame(rows)
    from results import quarter_end
    d["qdate"] = d["quarter"].map(quarter_end)
    d = d.merge(fq[["ticker", "qdate", "sales_yoy", "pat_yoy", "opm_yoy", "sales_accel"]],
                on=["ticker", "qdate"], how="left")
    d["react_bucket"] = pd.cut(d["reaction"], [-1, -0.08, -0.03, 0.03, 0.08, 5],
                               labels=["<-8%", "-8..-3%", "flat", "+3..8%", ">+8%"])
    d["pat_bucket"] = pd.cut(d["pat_yoy"], [-100, -0.1, 0.1, 0.3, 1000], labels=["PAT<-10%", "-10..10%", "10..30%", ">30%"])
    t1 = d.groupby("react_bucket", observed=True)[["post_xs_20", "post_xs_40", "post_xs_60"]].agg(["mean", "count"])
    t2 = d.groupby(["react_bucket", "pat_bucket"], observed=True)[["post_xs_40", "post_xs_60"]].agg(["mean", "count"])
    return d, t1, t2


def composite_test(p, ev, rdev, sets):
    """Out-of-sample style check: score sets of signals (mean of within-date percentile ranks) on the consensus
    panel, split the weeks into two halves, and compare top/bottom buckets with the whole universe."""
    p = p.sort_values("date").copy()

    def recent(events, datecol, valcol, days, agg):
        e = events[["ticker", datecol, valcol]].dropna()
        out = []
        for d in p["date"].unique():
            w = e[(e[datecol] <= d) & (e[datecol] > d - pd.Timedelta(days=days))]
            out.append(w.groupby("ticker")[valcol].agg(agg).rename(valcol + "_r").reset_index().assign(date=d))
        return pd.concat(out)
    p = p.merge(recent(ev, "date", "tp_chg", 30, "mean"), on=["date", "ticker"], how="left")
    p = p.merge(recent(rdev, "result_date", "reaction", 30, "last"), on=["date", "ticker"], how="left")
    p["neg_vol60"] = -p["vol60"]
    p["neg_to_resistance"] = -p["to_resistance"]
    p = p.rename(columns={"tp_chg_r": "brk_tp_chg_30d", "reaction_r": "result_reaction_30d"})
    q = p[p["liq_cr"] >= 20].copy()
    dates = sorted(q["date"].unique())
    half = dates[len(dates) // 2]
    rows = []
    for name, cols in sets.items():
        cols = [c for c in cols if c in q.columns]
        q["comp"] = pd.concat([q.groupby("date")[c].rank(pct=True) for c in cols], axis=1).mean(axis=1)
        q["pct"] = q.groupby("date")["comp"].rank(pct=True)
        for lab, sel in [("top5%", q["pct"] >= 0.95), ("top10%", q["pct"] >= 0.90), ("bottom10%", q["pct"] <= 0.10),
                         ("bottom10% F&O", (q["pct"] <= 0.10) & (q["is_fno"] == 1)), ("universe", q["pct"] >= 0)]:
            for per, ps in (("H1 to " + str(pd.Timestamp(half).date()), q["date"] < half),
                            ("H2 from " + str(pd.Timestamp(half).date()), q["date"] >= half)):
                g = q[sel & ps]
                hl, hs, hi = hit(g["trade_long"]), hit(g["trade_short"]), hit(g["inv_long"])
                rows.append(dict(set=name, bucket=lab, period=per, n=len(g), xs20=g["xs_20"].mean(),
                                 xs40=g["xs_40"].mean(), xs120=g["xs_120"].mean(),
                                 trade_long_success=hl["success"], trade_long_stop=hl["stopped"],
                                 trade_short_success=hs["success"], trade_short_stop=hs["stopped"],
                                 inv_success=hi["success"], inv_stop=hi["stopped"], inv_n=hi["n"]))
    return pd.DataFrame(rows), p


def promoter_backtest(sh, uni, fwd):
    """Quarter-on-quarter change in promoter holding (NSE filings) vs excess return after the filing date."""
    import features as F
    m = uni.set_index("nse_code")["ticker"].to_dict()
    s = sh.copy()
    s["ticker"] = s["symbol"].map(m)
    s = s.dropna(subset=["ticker"]).sort_values(["ticker", "qdate"])
    s["prom_chg"] = s.groupby("ticker")["promoter"].diff()
    s["date"] = s["submitted"].fillna(s["qdate"] + pd.Timedelta(days=21))
    s = s[(s["date"] >= pd.Timestamp("2023-06-01")) & s["prom_chg"].notna()]
    fp = F.panel({k: fwd[k] for k in ("xs_20", "xs_40", "xs_60", "xs_120")}, sorted(s["date"].unique()))
    e = s.merge(fp, on=["date", "ticker"], how="left")
    e["bucket"] = pd.cut(e["prom_chg"], [-100, -2, -0.25, 0.25, 1, 100],
                         labels=["cut >2pp", "cut 0.25-2pp", "unchanged", "up 0.25-1pp", "up >1pp"])
    t = e.groupby("bucket", observed=True)[["xs_20", "xs_40", "xs_60", "xs_120"]].agg(["mean", "count"])
    return e, t
