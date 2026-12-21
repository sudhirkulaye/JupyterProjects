"""Shortlist screen: which MOSL/AMBIT-covered stocks deserve a deep read this cycle.

This does NOT make calls. It ranks stocks on facts that point to a possible out-of-consensus story, so Claude reads
the right 15 names closely. One row per stock with:

- latest MOSL and AMBIT view: reco, TP, upside, lead analyst, analyst tier/score, analyst change, last TP/EPS move
- analyst vs consensus: each broker's FY2 EPS against Yahoo consensus for the same year (contrarian gap)
- consensus revisions 13 weeks (EPS, TP)
- expectations priced in: price move since the latest broker report vs the EPS revision in that report;
  price vs consensus TP / broker TPs; forward P/E against its own 1-year range; distance from 52-week high
- catalyst: estimated next results date (last result + ~91 days) inside 40 trading days
- latest Insight theme lines (Sudhir's summaries) for reading

Buckets (a stock can be in several):
  SHARP_BULL    a sharp-tier analyst is Buy with EPS >= 5 % above consensus or just upgraded estimates
  SHARP_BEAR    a sharp-tier analyst is Sell/Neutral or >= 5 % below consensus (avoid / short idea)
  STORY_LAG     estimates rising (13w EPS rev > 3 %) but price flat or down since the report / 60 days
  RUN_AHEAD     price above every TP, or P/E at the top of its range with no EPS upgrades (hype check)
  CATALYST      results due inside 40 trading days and a broker view that is clearly one-sided
  NEW_ANALYST   coverage moved to a new analyst recently (fresh opinion, check tone change)
"""
import numpy as np
import pandas as pd

import analysts as A
import data as D
import qconfig as Q

FY = lambda y: f"FY{int(y) % 100:02d}"


def _latest_events(ev, asof):
    ev = ev[(ev["broker"].isin(Q.TARGET_BROKERS)) & (ev["date"] <= asof)]
    ev = A.normalise_names(ev[ev["lead_analyst"].fillna("") != ""]) if len(ev) else ev
    return ev.sort_values("date").groupby(["ticker", "broker"]).tail(1)


def snapshot(asof=None, ev=None, px=None):
    ev = D.broker_events(fresh=False) if ev is None else ev
    px = D.prices(top_up=False) if px is None else px
    asof = pd.Timestamp(asof) if asof is not None else px["date"].max()
    sc = pd.read_csv(Q.ANALYSTS / "analyst_scorecard.csv")
    tier = {(r.broker, r.analyst): (r.tier, r.story_score) for r in sc.itertuples()}
    cons = D.consensus()
    cons = cons[cons["date"] <= asof]
    cby = D.consensus_by_fy()
    cby = cby[cby["date"] <= asof]
    last_cons = cons.sort_values("date").groupby("ticker").tail(1).set_index("ticker")
    pe_hist = cons[cons["date"] > asof - pd.Timedelta(days=365)].groupby("ticker")["fwd_pe"].agg(["min", "max", "median"])
    close = px[px["date"] <= asof].pivot(index="date", columns="ticker", values="close").sort_index()
    rd = D.result_dates()
    uni = D.universe().set_index("ticker")
    lat = _latest_events(ev, asof)
    ins = D.load_insight()
    ins = ins[(ins["kind"] == "STOCK") & (ins["date"] <= asof)]

    rows = []
    for t, g in lat.groupby("ticker"):
        if (asof - g["date"].max()).days > 200 or t not in close.columns:
            continue
        s = close[t].dropna()
        if len(s) < 60:
            continue
        p = float(s.iloc[-1])
        r = dict(ticker=t, price=p, asof=asof)
        if t in uni.index:
            u = uni.loc[t]
            r.update(name=u["short_name"], sector=u.get("sector_name_display"), sub_industry=u.get("sub_industry_name_display"),
                     mcap=u["marketcap"], is_fno=int(u["is_fno"] or 0))
        tps, sharp_bull, sharp_bear, new_an = [], [], [], []
        for b in Q.TARGET_BROKERS:
            e = g[g["broker"] == b]
            if e.empty:
                continue
            e = e.iloc[0]
            k = b.lower()
            ti, ss = tier.get((b, e["lead_analyst"]), (np.nan, np.nan))
            px_rep = s[s.index <= e["date"]]
            p_rep = float(px_rep.iloc[-1]) if len(px_rep) else np.nan
            fy2 = FY(e["fy0"] + 2) if np.isfinite(e["fy0"]) else None
            ce = cby[(cby["ticker"] == t) & (cby["fy"] == fy2)].sort_values("date")
            gap = e["eps_y2"] / ce["eps"].iloc[-1] - 1 if len(ce) and e["eps_y2"] and ce["eps"].iloc[-1] > 0 else np.nan
            r.update({f"{k}_date": e["date"].date(), f"{k}_reco": e["reco"], f"{k}_tp": e["tp"],
                      f"{k}_upside": e["tp"] / p - 1 if e["tp"] else np.nan, f"{k}_analyst": e["lead_analyst"],
                      f"{k}_tier": ti, f"{k}_score": ss, f"{k}_new_analyst": bool(e["analyst_change"]),
                      f"{k}_tp_chg": e["tp_chg"], f"{k}_eps_rev": e["eps_rev"], f"{k}_eps_vs_cons": gap,
                      f"{k}_px_since": p / p_rep - 1 if p_rep == p_rep and p_rep else np.nan})
            if e["tp"]:
                tps.append(e["tp"])
            bull = str(e["reco"]).lower() in ("buy", "strong buy", "add", "accumulate", "outperform")
            if ti == "sharp" and bull and ((gap == gap and gap >= 0.05) or (e["eps_rev"] == e["eps_rev"] and e["eps_rev"] >= 0.03)):
                sharp_bull.append(b)
            if ti == "sharp" and ((not bull) or (gap == gap and gap <= -0.05)):
                sharp_bear.append(b)
            if e["analyst_change"]:
                new_an.append(b)
        if t in last_cons.index:
            c = last_cons.loc[t]
            r.update(cons_tp=c["tp"], cons_upside=c["tp"] / p - 1 if c["tp"] else np.nan, n_analysts=c["n"],
                     eps_rev_13w=c["eps_rev_13w"], tp_rev_13w=c["tp_rev_13w"], fwd_pe=c["fwd_pe"])
            if c["tp"]:
                tps.append(c["tp"])
        if t in pe_hist.index and r.get("fwd_pe") == r.get("fwd_pe"):
            h = pe_hist.loc[t]
            r["pe_pos_1y"] = (r["fwd_pe"] - h["min"]) / (h["max"] - h["min"]) if h["max"] > h["min"] else np.nan
        r["ret_20"] = p / float(s.iloc[-21]) - 1
        r["ret_60"] = p / float(s.iloc[-61]) - 1
        r["ret_120"] = p / float(s.iloc[-121]) - 1 if len(s) > 121 else np.nan
        hi = s[s.index > asof - pd.Timedelta(days=365)].max()
        r["off_52w_high"] = p / hi - 1
        r["above_all_tp"] = bool(tps) and p > max(tps)
        rr = rd[rd["ticker"] == t].sort_values("result_date")
        if len(rr):
            nxt = rr["result_date"].iloc[-1] + pd.Timedelta(days=91)
            r["last_result"] = rr["result_date"].iloc[-1].date()
            r["next_result_est"] = nxt.date()
            r["result_in_window"] = bool(asof < nxt <= asof + pd.Timedelta(days=58))
        ii = ins[ins["ticker"] == t].sort_values("date").tail(2)
        r["insight_rows"] = ";".join(f"{x.broker}:{x.row}" for x in ii.itertuples())
        r["insight_theme"] = " || ".join(f"[{x.broker} {x.date:%d-%b}] {str(x.theme)[:220]}" for x in ii.itertuples())

        b = []
        if sharp_bull:
            b.append("SHARP_BULL")
        if sharp_bear:
            b.append("SHARP_BEAR")
        px_since = np.nanmin([r.get(f"{k.lower()}_px_since", np.nan) for k in Q.TARGET_BROKERS] + [np.inf])
        if r.get("eps_rev_13w", 0) == r.get("eps_rev_13w", 0) and r.get("eps_rev_13w", 0) > 0.03 and \
                (r["ret_60"] < 0.0 or px_since < 0.0):
            b.append("STORY_LAG")
        if r["above_all_tp"] or (r.get("pe_pos_1y", 0) == r.get("pe_pos_1y", 0) and r.get("pe_pos_1y", 0) > 0.9
                                 and (r.get("eps_rev_13w", 0) or 0) < 0.02):
            b.append("RUN_AHEAD")
        ups = [float(r[f"{k.lower()}_upside"]) for k in Q.TARGET_BROKERS
               if isinstance(r.get(f"{k.lower()}_upside"), (int, float)) and np.isfinite(r[f"{k.lower()}_upside"])]
        if r.get("result_in_window") and ups and (min(ups) > 0.2 or max(ups) < -0.05):
            b.append("CATALYST")
        if any(r.get(f"{k.lower()}_new_analyst") for k in Q.TARGET_BROKERS):
            b.append("NEW_ANALYST")
        r["buckets"] = ";".join(b)
        # read-priority: sharp analyst signals and story/price gaps first
        r["priority"] = (3 * len(sharp_bull) + 2 * ("STORY_LAG" in b) + 1.5 * ("CATALYST" in b) + 1.5 * len(sharp_bear)
                         + 1.0 * ("RUN_AHEAD" in b) + 0.5 * ("NEW_ANALYST" in b)
                         + 2 * np.clip(np.nanmax([r.get("mosl_eps_vs_cons", np.nan), r.get("ambit_eps_vs_cons", np.nan), 0]), 0, 0.3)
                         + 2 * np.clip(r.get("eps_rev_13w", 0) or 0, -0.2, 0.3))
        rows.append(r)
    out = pd.DataFrame(rows)
    out = out.sort_values("priority", ascending=False)
    return out


def write(out, tag=None):
    tag = tag or pd.Timestamp(out["asof"].iloc[0]).strftime("%Y%m%d")
    p = Q.SCREENS / f"{tag}_shortlist.csv"
    out.to_csv(p, index=False, float_format="%.4f", date_format="%Y-%m-%d")
    return p
