"""Quantitative calls system: command line.

    python run.py prepare            rebuild cleaned inputs (prices, consensus, broker events, results, fundamentals)
    python run.py download           fetch missing NSE delivery/F&O days, the F&O list, shareholding refresh
    python run.py backtest           all backtests -> backtest\\*.csv, and refresh the learning store
    python run.py screen [--date D]  candidate lists for the monthly review -> screens\\YYYYMMDD_*.csv
    python run.py score  [--date D]  mark every call to market -> calls\\current_calls.csv, call_scorecard.csv
    python run.py monthly            prepare + download + backtest + score + screen (the second-last weekend run)

The program never writes to the source files or the database. Calls themselves are made in the monthly review
(Claude reads the screens, the learning store and the charts, then adds rows to calls\\call_log.csv).
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

import config as C


def log(msg):
    print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)


def _newest_mtime(paths):
    return max((p.stat().st_mtime for p in paths if p.exists()), default=0)


def prepare(full=False):
    import brokers
    import consensus
    import prices
    import results
    log("universe and prices (MySQL, read only)")
    uni = prices.load_universe()
    raw = consensus.read_weekly()
    rep = brokers.load_reports()
    want = set(uni.loc[(uni["is_nse500"] == 1) | (uni["is_bse500"] == 1), "ticker"]) | set(raw["ticker"]) | set(rep["ticker"])
    px = prices.load_prices(sorted(want))
    nifty = prices.load_nifty("2022-01-01")
    pd.to_pickle(uni, C.DATA / "universe.pkl")
    pd.to_pickle(px, C.DATA / "prices.pkl")
    pd.to_pickle(nifty, C.DATA / "nifty.pkl")
    pd.to_pickle(prices.load_sector_indices(), C.DATA / "sector_indices.pkl")
    log(f"  {px['ticker'].nunique()} stocks, {px['date'].min():%Y-%m-%d} .. {px['date'].max():%Y-%m-%d}")
    log("consensus: clean + features")
    cl = consensus.clean(raw, px)
    pd.to_pickle(cl, C.DATA / "consensus_clean.pkl")
    cw = consensus.weekly_features(cl)
    pd.to_pickle(cw, C.DATA / "consensus_weekly.pkl")
    fl = cl["flag"].str.split(";").explode()
    fl[fl != ""].value_counts().rename("rows").to_csv(C.DATA / "consensus_flags_summary.csv")
    cl[cl["flag"] != ""].to_csv(C.DATA / "consensus_flagged_rows.csv", index=False, date_format="%Y-%m-%d")
    log(f"  {cw['date'].nunique()} weeks, {cw['ticker'].nunique()} stocks; flags: "
        + ", ".join(f"{k} {v}" for k, v in fl[fl != ''].value_counts().items()))
    log("broker events")
    pd.to_pickle(brokers.events(rep), C.DATA / "broker_events.pkl")
    log("result dates and fundamentals (Screener workbooks)")
    pd.to_pickle(results.result_dates(), C.DATA / "result_dates.pkl")
    fp = C.DATA / "fundamentals.pkl"
    folders = [p for p in C.QR.iterdir() if p.is_dir() and p.name[:2] == "20"]
    if full or not fp.exists() or _newest_mtime(folders) > fp.stat().st_mtime:
        pd.to_pickle(results.fundamentals(), fp)
    else:
        log("  fundamentals cache is current")


def download():
    import nse_download as N
    px = pd.read_pickle(C.DATA / "prices.pkl")
    uni = pd.read_pickle(C.DATA / "universe.pkl").set_index("ticker")
    days = sorted(pd.Timestamp(d) for d in px.loc[px["src"] == "NSE", "date"].unique() if d >= pd.Timestamp("2025-06-01"))
    log(f"NSE delivery and F&O catch-up over {len(days)} trading days")
    g = N.catch_up(days, log=log)
    log(f"  +{g['delivery']} delivery days, +{g['fo']} F&O days, {len(g['missing'])} not published")
    N.fo_lots()
    syms = sorted({uni.loc[t, "nse_code"] for t in px.loc[px["src"] == "NSE", "ticker"].unique()
                   if t in uni.index and uni.loc[t, "nse_code"]})
    log(f"shareholding refresh ({len(syms)} symbols, only those older than 20 days)")
    log("  fetched %d symbols, %d rows" % N.shareholding(syms, log=log))


def backtest():
    import backtest as B
    import features as F
    px = pd.read_pickle(C.DATA / "prices.pkl")
    uni = pd.read_pickle(C.DATA / "universe.pkl")
    nifty = pd.read_pickle(C.DATA / "nifty.pkl")
    cw = pd.read_pickle(C.DATA / "consensus_weekly.pkl")
    ev = pd.read_pickle(C.DATA / "broker_events.pkl")
    rd = pd.read_pickle(C.DATA / "result_dates.pkl")
    fund = pd.read_pickle(C.DATA / "fundamentals.pkl")
    log("technicals, forward returns, rule outcomes")
    tech, fwd = F.technicals(px, nifty), F.forward(px, nifty)
    pd.to_pickle(tech, C.DATA / "tech.pkl")
    pd.to_pickle(fwd, C.DATA / "fwd.pkl")
    c = tech["ret_5"]
    wk = [d for d in c.index[c.index >= pd.Timestamp("2024-01-05")] if d.weekday() == 4]
    oc = F.rule_outcomes(px, sorted(set(wk) | set(cw["date"].unique())))
    pd.to_pickle(oc, C.DATA / "outcomes.pkl")
    log("consensus signals")
    p, ic_c, qs_c = B.consensus_backtest(cw, tech, fwd, oc, uni)
    ic_c.to_csv(C.BACKTEST / "consensus_ic.csv", index=False)
    qs_c.to_csv(C.BACKTEST / "consensus_quintiles.csv", index=False)
    log("technical signals (2024 onwards, liquid stocks)")
    pt, ic_t, qs_t = B.technical_backtest(tech, fwd, oc, uni)
    ic_t.to_csv(C.BACKTEST / "technical_ic.csv", index=False)
    qs_t.to_csv(C.BACKTEST / "technical_quintiles.csv", index=False)
    base = {k: B.hit(pt[k]).to_dict() for k in ("trade_long", "trade_short", "inv_long")}
    log("broker events and analysts")
    e, out = B.broker_backtest(ev, fwd, nifty)
    pd.to_pickle(e, C.DATA / "broker_event_returns.pkl")
    for k, v in out.items():
        v.to_csv(C.BACKTEST / f"broker_{k}.csv", index=False)
    an = B.analyst_scores(e)
    an.to_csv(C.LEARN / "analyst_scores.csv", index=False)
    log("results: post-result drift")
    d, t1, t2 = B.results_backtest(rd, fund, px, nifty)
    pd.to_pickle(d, C.DATA / "result_events.pkl")
    t1.to_csv(C.BACKTEST / "results_reaction.csv")
    t2.to_csv(C.BACKTEST / "results_reaction_pat.csv")
    log("composite scores (two halves)")
    import signals as S
    w = S.knowledge().get("weights", S.DEFAULT_WEIGHTS)
    sets = {"TRADE weights": list(w["TRADE"]), "INVEST weights": list(w["INVEST"]),
            "consensus only": ["tp_rev_13w", "eps_rev_13w"],
            "technical only": ["off_52w_high", "neg_vol60", "sma200_slope"]}
    comp, _ = B.composite_test(p, ev, d, sets)
    comp.to_csv(C.BACKTEST / "composite_test.csv", index=False)
    extra = delivery_oi_backtest(tech, fwd, uni)
    import nse_download as N
    sh = N.load_shareholding()
    if len(sh):
        _, tp = B.promoter_backtest(sh, uni, fwd)
        tp.to_csv(C.BACKTEST / "promoter_change.csv")
    # learning store: append this run's ICs to the history, so drifts in what works are visible month to month
    stamp = pd.Timestamp.today().strftime("%Y-%m-%d")
    hist = pd.concat([ic_c.assign(family="consensus"), ic_t.assign(family="technical")] +
                     ([extra.assign(family="delivery_oi")] if extra is not None and len(extra) else []))
    hist.insert(0, "run_date", stamp)
    hp = C.LEARN / "signal_ic_history.csv"
    hist.to_csv(hp, mode="a", header=not hp.exists(), index=False)
    an.assign(run_date=stamp).to_csv(C.LEARN / "analyst_scores_history.csv", mode="a",
                                     header=not (C.LEARN / "analyst_scores_history.csv").exists(), index=False)
    kp = C.LEARN / "knowledge.json"
    k = json.loads(kp.read_text(encoding="utf-8")) if kp.exists() else {"weights": S.DEFAULT_WEIGHTS}
    k["base_rates"] = {kk: {a: (None if pd.isna(b) else round(float(b), 3)) for a, b in v.items()} for kk, v in base.items()}
    k["last_backtest"] = stamp
    kp.write_text(json.dumps(k, indent=2, default=str), encoding="utf-8")
    log("backtest done")


def delivery_oi_backtest(tech, fwd, uni):
    """Delivery % change and futures OI change vs forward excess return (weekly, F&O / liquid stocks)."""
    import backtest as B
    import features as F
    import nse_download as N
    dl, fo = N.load("delivery"), N.load("fo")
    if dl.empty or fo.empty:
        return None
    m = uni.set_index("nse_code")["ticker"].to_dict()
    dl["ticker"] = dl["symbol"].map(m)
    fo["ticker"] = fo["symbol"].map(m)
    dp = dl.dropna(subset=["ticker"]).pivot_table(index="date", columns="ticker", values="deliv_per")
    oi = fo.dropna(subset=["ticker"]).pivot_table(index="date", columns="ticker", values="fut_oi")
    pcr = fo.dropna(subset=["ticker"]).assign(p=lambda x: x["put_oi"] / x["call_oi"]).pivot_table(
        index="date", columns="ticker", values="p")
    feats = {"deliv_chg": dp.rolling(20, min_periods=15).mean() - dp.rolling(90, min_periods=60).mean(),
             "deliv_20": dp.rolling(20, min_periods=15).mean(),
             "oi_chg_20": oi / oi.shift(20) - 1, "pcr": pcr}
    r20 = tech["ret_20"].reindex(oi.index)
    feats["oi_x_price"] = np.sign(r20) * feats["oi_chg_20"]          # long build-up > 0, short build-up < 0
    dates = [d for d in dp.index if d.weekday() == 4 and d >= dp.index.min() + pd.Timedelta(days=130)]
    p = F.panel({**feats, **{k: fwd[k] for k in ("xs_20", "xs_40")}, "liq_cr": tech["liq_cr"]}, dates)
    p = p[p["liq_cr"] >= 20]
    ic = B.ic_table(p, list(feats), ["xs_20", "xs_40"], min_n=40)
    ic.to_csv(C.BACKTEST / "delivery_oi_ic.csv", index=False)
    return ic


def screen(date=None):
    import features as F
    import signals as S
    px = pd.read_pickle(C.DATA / "prices.pkl")
    d = pd.Timestamp(date) if date else px["date"].max()
    d = px.loc[px["date"] <= d, "date"].max()
    tech = pd.read_pickle(C.DATA / "tech.pkl")
    s = S.snapshot(d, px, tech, pd.read_pickle(C.DATA / "consensus_weekly.pkl"),
                   pd.read_pickle(C.DATA / "broker_events.pkl"), pd.read_pickle(C.DATA / "result_events.pkl"),
                   pd.read_pickle(C.DATA / "fundamentals.pkl"), pd.read_pickle(C.DATA / "universe.pkl"),
                   pd.read_csv(C.LEARN / "analyst_scores.csv") if (C.LEARN / "analyst_scores.csv").exists()
                   else pd.DataFrame())
    suit = S.suitability(s, pd.read_pickle(C.DATA / "consensus_clean.pkl"))
    s = s.join(suit[["suitable", "why_not", "flags_13w"]])
    out = C.OUT / "screens"
    out.mkdir(exist_ok=True)
    tag = f"{d:%Y%m%d}"
    s.to_csv(out / f"{tag}_all_signals.csv", date_format="%Y-%m-%d")
    show = ["short_name", "score", "pct", "suitable", "why_not", "is_fno", "liq_cr", "marketcap", "sector_name_display",
            "tp_rev_8w", "tp_rev_13w", "eps_rev_13w", "tp_upside", "n", "off_52w_high", "dist_sma200", "sma200_slope",
            "rsi14", "vol60", "to_resistance", "to_support", "brk_tp_chg_30d", "brk_tp_chg_90d",
            "MOSL_reco", "MOSL_tp", "MOSL_date", "MOSL_analyst", "MOSL_analyst_score", "MOSL_event",
            "AMBIT_reco", "AMBIT_tp", "AMBIT_date", "AMBIT_analyst", "AMBIT_analyst_score", "AMBIT_event",
            "last_result_date", "result_reaction", "sales_yoy", "pat_yoy", "deliv_chg", "oi_chg_20", "pcr"]
    tr = S.rank(s, "TRADE")
    inv = S.rank(s, "INVEST")
    keep = lambda x: x[[c for c in show if c in x.columns]]
    keep(tr.head(40)).to_csv(out / f"{tag}_trade_long.csv", date_format="%Y-%m-%d")
    keep(tr[tr["is_fno"] == 1].sort_values("score").head(25)).to_csv(out / f"{tag}_trade_short_fno.csv",
                                                                         date_format="%Y-%m-%d")
    keep(inv.head(40)).to_csv(out / f"{tag}_invest_long.csv", date_format="%Y-%m-%d")
    suit.to_csv(C.LEARN / "stock_suitability.csv")
    holdings_signals(s, tr, inv, tag)
    log(f"screens for {d:%Y-%m-%d} (consensus week {s['consensus_date'].iloc[0]:%Y-%m-%d}) in {out}")
    return s, tr, inv


def holdings_signals(s, tr, inv, tag):
    """Quant facts for the fund's existing holdings (calls\\holdings.csv, kept by Sudhir / the master project) ->
    calls\\holdings_signals.csv. The hold / reduce / exit opinion itself (holdings_opinion.csv) is written by
    Claude in the review and is not part of the scorecard."""
    import signals as S
    hp = C.CALLS / "holdings.csv"
    if not hp.exists():
        return
    h = pd.read_csv(hp)
    h = h[h["symbol"] != "CASH"]
    tr0, inv0 = S.rank(s, "TRADE", liq_min=0), S.rank(s, "INVEST", liq_min=0)
    x = s.reindex(h["symbol"])
    x["trade_pct"], x["invest_pct"] = tr0["pct"].reindex(x.index), inv0["pct"].reindex(x.index)
    cols = ["short_name", "trade_pct", "invest_pct", "suitable", "why_not", "liq_cr", "n", "tp_upside", "tp_rev_13w",
            "eps_rev_13w", "off_52w_high", "dist_sma50", "dist_sma200", "sma200_slope", "rsi14", "ret_60", "ret_250",
            "vol60", "result_reaction", "last_result_date", "sales_yoy", "pat_yoy", "promoter_chg_q",
            "MOSL_reco", "MOSL_tp", "MOSL_tp_chg", "AMBIT_reco", "AMBIT_tp", "AMBIT_tp_chg", "pcr"]
    x = x[[c for c in cols if c in x.columns]]
    x.insert(0, "weight_pct", h.set_index("symbol")["weight_pct"])
    x.insert(0, "review_date", s["review_date"].iloc[0])
    x.to_csv(C.CALLS / "holdings_signals.csv", date_format="%Y-%m-%d")


def score(date=None):
    import calls
    px = pd.read_pickle(C.DATA / "prices.pkl")
    nifty = pd.read_pickle(C.DATA / "nifty.pkl")
    lg = calls.load_log()
    sc, cur = calls.score(lg, px, nifty, asof=date)
    calls.write_outputs(sc, cur, px, nifty)
    log(f"{len(lg)} calls in the log; {int((sc['outcome'] == 'OPEN').sum()) if len(sc) else 0} open")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "download", "backtest", "screen", "score", "monthly"])
    ap.add_argument("--date")
    ap.add_argument("--full", action="store_true", help="prepare: re-read every Screener workbook")
    a = ap.parse_args()
    if a.cmd in ("prepare", "monthly"):
        prepare(a.full)
    if a.cmd in ("download", "monthly"):
        download()
    if a.cmd in ("backtest", "monthly"):
        backtest()
    if a.cmd in ("score", "monthly"):
        score(a.date)
    if a.cmd in ("screen", "monthly"):
        screen(a.date)


if __name__ == "__main__":
    main()
