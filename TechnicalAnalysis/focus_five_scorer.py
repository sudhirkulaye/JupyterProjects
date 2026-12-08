#!/usr/bin/env python3
"""
focus_five_scorer.py — Focus Five scoring engine (quant + qual blend)
=====================================================================
Encodes the SystemPrompt Section 5 scoring model as executable, auditable code.
Run EVERY session. The same inputs must always produce the same outputs; logic
changes happen only through a version bump + CHANGELOG entry + manager approval.

Inputs:
  1. YahooConsensusHistory.csv          — weekly consensus snapshots
  2. AnalystViewTracker_ForUpload.xlsx  — broker views (sheet: AnalystsReco)
  3. AnalystVeiwInsight_ForUpload.xlsx  — Tracker sheet (Mcap -> cap bucket,
                                          Industry -> financials detection)
  4. QualScores.md (optional, --qual)   — persistent qualitative sub-scores
                                          maintained by the qualitative
                                          sub-system (rubric in SystemPrompt §5)

Output:
  quant_scores_[date].csv  — per-ticker quant factors + (if --qual) blended
  Total_Score and Suggested_Action, with full factor breakdown for audit.

USAGE:
  python3 focus_five_scorer.py [--uploads DIR] [--out DIR]
         [--decade T1,T2,...] [--qual QualScores.md]
"""

import argparse, json, os, re
from datetime import date

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# VERSIONING
# ----------------------------------------------------------------------------
SCORING_VERSION = "v1.3"
CHANGELOG = {
    "v1.3": "2026-08-30 — TP DATA-QUALITY GUARDS (manager-approved Session 13; "
            "proposed Session 8, recurrence documented 6x incl. ANGELONE 245% "
            "stale pre-split KOTAK TP and CAMS 139% split-mismatch): "
            "(a) broker rows older than 180 days are EXCLUDED from TP "
            "averaging (stale -5 penalty and all other uses of latest rows "
            "unchanged); (b) blended TP upside > 100% -> [TP_OUTLIER] flag, "
            "TP factor capped at 50% of factor max pending manual audit. "
            "No other logic changes.",
    "v1.0": "2026-07-02 — Initial release. Yahoo 2-yr fwd EPS growth, broker "
            "Y2 EPS growth, blended TP appreciation, PEG proxy, ROCE "
            "trajectory, revision bonuses/penalties, decade floors.",
    "v1.2": "2026-07-03 — PRICE SOURCE CORRECTION (SystemPrompt v1.12): the "
            "Insight Tracker sheet Price is updated DAILY and is the freshest "
            "price; Yahoo Current Price is a weekly snapshot. Current price "
            "now = Tracker Price when available (Price_Source=Tracker), else "
            "Yahoo snapshot price (Price_Source=Yahoo). Fwd PE, PEG and all "
            "TP-upside math use this current price; Yahoo TP upside is "
            "recomputed as TP(Avg)/current_price - 1 instead of the "
            "snapshot-dated precomputed column.",
    "v1.1": "2026-07-03 — Manager-approved fixes (SystemPrompt v1.11): "
            "(a) FINANCIALS: PEG proxy invalid for banks/NBFC/insurance — "
            "factor dropped, its points redistributed 50/50 to the two EPS "
            "growth factors (fixes ICICIBANK artifact); "
            "(b) BASE-EFFECT GUARD: EPS growth inputs capped at 100%, raw "
            ">100% flagged [BASE_EFFECT] (fixes TMPV +286% distortion); "
            "(c) MIXED-REVISION NETTING: contradictory revision flags across "
            "sources -> [MIXED] flag, HALF the net adjustment applied; "
            "(d) QUAL BLEND: optional QualScores.md merge -> Total_Score, "
            "entry-bar check (65 std / 55 decade) and Suggested_Action.",
}

WEIGHTS = {
    "LM": {"eps_yahoo": 15, "eps_broker": 15, "tp_upside": 10, "peg": 10, "roce": 10},
    "SC": {"eps_yahoo": 11, "eps_broker": 11, "tp_upside": 8,  "peg": 8,  "roce": 7},
}
REVISION_ADJ = {
    "EPS_UPGRADED": +3, "EPS_DOWNGRADED": -5,
    "TP_RAISED": +2, "TP_CUT": -3,
    "UPGRADED_TO_BUY": +3, "DOWNGRADED": -5,
}
POS_FLAGS = {"EPS_UPGRADED", "TP_RAISED", "UPGRADED_TO_BUY"}
NEG_FLAGS = {"EPS_DOWNGRADED", "TP_CUT", "DOWNGRADED"}
CAP_BANDS_CR = {"LARGE": 100_000, "MID": 30_000}
ENTRY_BAR_STANDARD, ENTRY_BAR_DECADE = 65, 55
GROWTH_CAP = 1.00  # v1.1 base-effect guard


# ---------------------------------------------------------------- scales ----
def scale_eps_growth(g):
    """>30%=100%, 20-30%=80%, 10-20%=55%, <10%=20%. Input capped upstream."""
    if g is None or pd.isna(g): return None
    if g > 0.30: return 1.00
    if g > 0.20: return 0.80
    if g > 0.10: return 0.55
    return 0.20

def scale_tp_upside(u):
    if u is None or pd.isna(u): return None
    if u > 0.30: return 1.00
    if u > 0.20: return 0.80
    if u > 0.10: return 0.50
    return 0.20

def scale_peg(peg):
    if peg is None or pd.isna(peg) or peg < 0: return 0.10
    if peg < 1.0: return 1.00
    if peg < 1.5: return 0.70
    if peg < 2.0: return 0.40
    return 0.10

def scale_roce(y0, y2):
    if pd.isna(y0) or pd.isna(y2): return None
    d = y2 - y0
    if d > 0.005: return 1.00
    if d < -0.005: return 0.20
    return 0.60


# ---------------------------------------------------------------- loaders ---
def load_yahoo(path):
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    for c in ["EPS(Avg)", "EPS_Growth_(Avg)", "TP(Avg)", "TP_Appreciation_(Avg)",
              "Current Price", "#Count"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def load_brokers(path):
    r = pd.read_excel(path, sheet_name="AnalystsReco")
    r["Date"] = pd.to_datetime(r["Date"], errors="coerce")
    for c in ["EPS Y1", "EPS Y2", "EPS g%", "Target", "ROCE% Y0", "ROCE% Y2"]:
        r[c] = pd.to_numeric(r[c], errors="coerce")
    return r

def parse_mcap(s):
    if pd.isna(s): return np.nan
    s = str(s).replace(",", "").replace("Cr", "").strip()
    if s.endswith("K"): return float(s[:-1]) * 1000
    try: return float(s)
    except ValueError: return np.nan

def load_tracker_meta(insight_path):
    """Mcap per ticker + financials detection via forward-filled Industry."""
    t = pd.read_excel(insight_path, sheet_name="Tracker")
    t["Industry"] = t["Industry"].ffill()
    t = t[t["Ticker"].notna()].copy()
    t["Mcap_Cr"] = t["Market Cap"].apply(parse_mcap)
    t["Is_Fin"] = t["Industry"].astype(str).str.upper().str.contains("FINANCIAL")
    t["Px"] = pd.to_numeric(t["Price"], errors="coerce")
    return (t.set_index("Ticker")["Mcap_Cr"].to_dict(),
            t.set_index("Ticker")["Is_Fin"].to_dict(),
            t.set_index("Ticker")["Px"].to_dict())

def load_qual(path):
    """Parse QualScores.md table -> {ticker: (qual, status, decade_flag)}.
    Expected row: | TICKER | bucket | qual | status | decade | date | reason |"""
    out = {}
    if not path or not os.path.exists(path): return out
    for line in open(path):
        m = re.match(r"\|\s*([A-Z0-9\-&\.]+)\s*\|([^|]*)\|\s*([0-9]+(?:\.[0-9]+)?)\s*\|([^|]*)\|([^|]*)\|", line)
        if m:
            tk = m.group(1).strip()
            qual = float(m.group(3))
            status = m.group(4).strip().upper()
            decade = "Y" in m.group(5).strip().upper()
            out[tk] = (qual, status, decade)
    return out

def cap_bucket(mcap_cr):
    if pd.isna(mcap_cr): return "UNKNOWN"
    if mcap_cr > CAP_BANDS_CR["LARGE"]: return "LARGE"
    if mcap_cr >= CAP_BANDS_CR["MID"]: return "MID"
    return "SMALL"


# ---------------------------------------------------------- factor extract --
def yahoo_factors(ydf, ticker):
    g = ydf[ydf["YAHOO Ticker"] == ticker]
    if g.empty: return {}
    dates = sorted(g["Date"].unique())
    latest = g[g["Date"] == dates[-1]].sort_values("FIN Yr")
    fwd = latest.tail(2)
    out = {"price_yahoo": latest["Current Price"].iloc[-1],
           "n_snapshots": len(dates),
           "snapshot_date": pd.Timestamp(dates[-1]).date().isoformat(),
           "analyst_count": int(latest["#Count"].max())}
    growths = fwd["EPS_Growth_(Avg)"].dropna()
    out["eps_growth_yahoo_raw"] = growths.mean() if len(growths) else np.nan
    out["tp_avg_fwd"] = fwd["TP(Avg)"].dropna().mean()  # consensus TP level
    y1 = fwd.iloc[0] if len(fwd) else None
    out["eps_y1"] = (y1["EPS(Avg)"] if y1 is not None and pd.notna(y1["EPS(Avg)"])
                     and y1["EPS(Avg)"] > 0 else np.nan)
    flags = []
    if len(dates) >= 2:
        prev = g[g["Date"] == dates[-2]]
        for fy in fwd["FIN Yr"]:
            cr, pr = latest[latest["FIN Yr"] == fy], prev[prev["FIN Yr"] == fy]
            if cr.empty or pr.empty: continue
            ce, pe = cr["EPS(Avg)"].iloc[0], pr["EPS(Avg)"].iloc[0]
            if pd.notna(ce) and pd.notna(pe) and pe != 0:
                chg = ce / pe - 1
                if chg > 0.05: flags.append("EPS_UPGRADED")
                elif chg < -0.05: flags.append("EPS_DOWNGRADED")
            ct, pt = cr["TP(Avg)"].iloc[0], pr["TP(Avg)"].iloc[0]
            if pd.notna(ct) and pd.notna(pt) and pt != 0:
                tchg = ct / pt - 1
                if tchg > 0.02: flags.append("TP_RAISED")
                elif tchg < -0.02: flags.append("TP_CUT")
    else:
        flags.append("INSUFFICIENT_HISTORY")
    out["yahoo_flags"] = sorted(set(flags))
    return out


def broker_factors(bdf, ticker, yahoo_price):
    """v1.10 hard rule preserved: current upside uses YAHOO price only."""
    g = bdf[bdf["Ticker"] == ticker]
    if g.empty: return {}
    out, flags, latest_rows = {}, [], []
    for broker, bg in g.groupby("Broker"):
        bg = bg.sort_values("Date")
        latest_rows.append(bg.iloc[-1])
        qs = bg.dropna(subset=["Quarter"])
        if qs["Quarter"].nunique() >= 2:
            last_two = qs.drop_duplicates("Quarter", keep="last").tail(2)
            prev, cur = last_two.iloc[0], last_two.iloc[1]
            if pd.notna(cur["EPS Y1"]) and pd.notna(prev["EPS Y1"]) and prev["EPS Y1"] != 0:
                d = cur["EPS Y1"] / prev["EPS Y1"] - 1
                if d > 0.03: flags.append("EPS_UPGRADED")
                elif d < -0.03: flags.append("EPS_DOWNGRADED")
            if pd.notna(cur["Target"]) and pd.notna(prev["Target"]):
                if cur["Target"] > prev["Target"]: flags.append("TP_RAISED")
                elif cur["Target"] < prev["Target"]: flags.append("TP_CUT")
            rp, rc = str(prev["Reco"]).lower(), str(cur["Reco"]).lower()
            if rp != rc:
                if "buy" in rc: flags.append("UPGRADED_TO_BUY")
                elif rc in ("neutral", "sell", "reduce", "hold"): flags.append("DOWNGRADED")
    lr = pd.DataFrame(latest_rows)
    out["brokers"] = "; ".join(f"{r['Broker']}:{r['Reco']}@{r['Target']}" for _, r in lr.iterrows())
    out["eps_growth_broker_raw"] = lr["EPS g%"].dropna().mean()
    # v1.3(a): rows older than 180 days are excluded from TP averaging ONLY
    # (stale -5 penalty, brokers string, EPS/ROCE aggregation unchanged)
    tp_fresh = lr[(pd.Timestamp.today() - lr["Date"]).dt.days <= 180]
    tps = tp_fresh["Target"].dropna()
    if len(lr["Target"].dropna()) > len(tps):
        flags.append("TP_STALE_ROW_EXCLUDED")
    out["tp_upside_broker"] = ((tps / yahoo_price - 1).mean()
                               if pd.notna(yahoo_price) and yahoo_price > 0 and len(tps)
                               else np.nan)
    out["roce_y0"] = lr["ROCE% Y0"].dropna().mean()
    out["roce_y2"] = lr["ROCE% Y2"].dropna().mean()
    out["stale_days"] = (pd.Timestamp.today() - lr["Date"].max()).days
    out["broker_flags"] = sorted(set(flags))
    return out


# ------------------------------------------------------------- composite ----
def score_ticker(ticker, ydf, bdf, mcap_cr, is_fin=False, decade=False,
                 tracker_price=np.nan):
    yf = yahoo_factors(ydf, ticker)
    if not yf: return None
    # v1.2 PRICE HIERARCHY: Tracker sheet price (daily) > Yahoo snapshot price
    if pd.notna(tracker_price) and tracker_price > 0:
        cur_price, price_source = tracker_price, "Tracker"
    else:
        cur_price, price_source = yf.get("price_yahoo"), "Yahoo"
    bf = broker_factors(bdf, ticker, cur_price)
    bucket = cap_bucket(mcap_cr)
    w = dict(WEIGHTS["SC"] if bucket == "SMALL" else WEIGHTS["LM"])
    extra_flags = []

    # v1.1 FINANCIALS RULE: PEG invalid -> drop factor, redistribute 50/50
    if is_fin:
        half = w["peg"] / 2.0
        w["eps_yahoo"] += half; w["eps_broker"] += half; w["peg"] = 0
        extra_flags.append("FIN_NO_PEG")

    # v1.1 BASE-EFFECT GUARD: cap growth inputs at 100%
    def capg(raw):
        if pd.isna(raw): return raw
        if raw > GROWTH_CAP:
            if "BASE_EFFECT" not in extra_flags: extra_flags.append("BASE_EFFECT")
            return GROWTH_CAP
        return raw
    g_yahoo = capg(yf.get("eps_growth_yahoo_raw"))
    g_broker = capg(bf.get("eps_growth_broker_raw"))

    f1 = scale_eps_growth(g_yahoo)
    f2 = scale_eps_growth(g_broker)
    tp_up_yahoo = (yf["tp_avg_fwd"] / cur_price - 1
                   if pd.notna(yf.get("tp_avg_fwd")) and pd.notna(cur_price) and cur_price > 0
                   else np.nan)
    ups = [u for u in (tp_up_yahoo, bf.get("tp_upside_broker")) if pd.notna(u)]
    tp_up = np.mean(ups) if ups else np.nan
    f3 = scale_tp_upside(tp_up)
    if decade and f3 is not None: f3 = max(f3, 0.50)   # decade: TP not penalised
    # v1.3(b): blended TP upside > 100% is treated as a data-quality outlier
    # (stale/pre-split TPs, split mismatches, thin consensus) -> flag + cap
    # the TP factor at 50% of max pending manual audit.
    if pd.notna(tp_up) and tp_up > 1.0 and f3 is not None:
        f3 = min(f3, 0.50)
        extra_flags.append("TP_OUTLIER")
    fwd_pe = (cur_price / yf["eps_y1"]
              if pd.notna(yf.get("eps_y1")) and pd.notna(cur_price) else np.nan)
    peg = np.nan
    if not is_fin and pd.notna(fwd_pe) and pd.notna(g_yahoo) and g_yahoo != 0:
        peg = fwd_pe / (g_yahoo * 100)
    f4 = None if is_fin else scale_peg(peg)
    if decade and f4 is not None: f4 = max(f4, 0.70)   # decade: PEG not penalised
    f5 = scale_roce(bf.get("roce_y0", np.nan), bf.get("roce_y2", np.nan))

    parts, missing = {}, []
    for name, frac in [("eps_yahoo", f1), ("eps_broker", f2), ("tp_upside", f3),
                       ("peg", f4), ("roce", f5)]:
        if w[name] == 0:
            parts[name] = 0.0
        elif frac is None:
            parts[name] = 0.30 * w[name]   # missing data: conservative 30% + flag
            missing.append(name)
        else:
            parts[name] = frac * w[name]
    quant = sum(parts.values())

    # Revision adjustments — v1.1 MIXED-REVISION NETTING
    all_flags = sorted(set(yf.get("yahoo_flags", []) + bf.get("broker_flags", [])))
    net = sum(REVISION_ADJ.get(f, 0) for f in all_flags)
    has_pos = any(f in POS_FLAGS for f in all_flags)
    has_neg = any(f in NEG_FLAGS for f in all_flags)
    if has_pos and has_neg:
        net = round(net / 2.0, 1)
        extra_flags.append("MIXED")
    rev_adj = net
    stale = bf.get("stale_days")
    if stale is not None and stale > 90:
        rev_adj -= 5
        extra_flags.append("STALE>90D")

    all_out_flags = all_flags + extra_flags
    return {
        "Ticker": ticker, "Cap_Category": bucket,
        "Mcap_Cr": round(mcap_cr) if pd.notna(mcap_cr) else np.nan,
        "Financial": is_fin, "Decade_Path": decade,
        "Quant_Score": round(quant + rev_adj, 1),
        "Quant_Raw": round(quant, 1), "Revision_Adj": rev_adj,
        "EPS_Growth_Yahoo": None if pd.isna(yf.get("eps_growth_yahoo_raw", np.nan)) else round(yf["eps_growth_yahoo_raw"], 3),
        "EPS_Growth_Broker": None if pd.isna(bf.get("eps_growth_broker_raw", np.nan)) else round(bf["eps_growth_broker_raw"], 3),
        "TP_Upside": None if pd.isna(tp_up) else round(tp_up, 3),
        "PEG_Proxy": None if pd.isna(peg) else round(peg, 2),
        "ROCE_Trend": (None if f5 is None else {1.0: "Expanding", 0.6: "Stable", 0.2: "Compressing"}.get(f5)),
        "Revision_Flag": "|".join(all_out_flags),
        "Missing_Factors": "|".join(missing),
        "Current_Price": cur_price, "Price_Source": price_source,
        "Yahoo_Price": yf.get("price_yahoo"), "Yahoo_Snapshots": yf.get("n_snapshots"),
        "Brokers": bf.get("brokers", ""),
        "Score_Breakdown": json.dumps({k: round(v, 1) for k, v in parts.items()}),
    }


def suggested_action(total, decade, status):
    if status in ("CONFLICT", "AVOID"): return status  # qual subsystem veto
    bar = ENTRY_BAR_DECADE if decade else ENTRY_BAR_STANDARD
    if total >= bar: return "ENTER/HOLD"
    if total >= 50: return "WATCH"
    return "PASS"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uploads", default="/mnt/user-data/uploads")
    ap.add_argument("--out", default=".")
    ap.add_argument("--decade", default="", help="comma-separated DECADE tickers (from SelfLearningLog B4)")
    ap.add_argument("--qual", default="", help="path to QualScores.md")
    args = ap.parse_args()

    ydf = load_yahoo(os.path.join(args.uploads, "YahooConsensusHistory.csv"))
    bdf = load_brokers(os.path.join(args.uploads, "AnalystViewTracker_ForUpload.xlsx"))
    caps, fins, pxs = load_tracker_meta(os.path.join(args.uploads, "AnalystVeiwInsight_ForUpload.xlsx"))
    decade_set = {t.strip().upper() for t in args.decade.split(",") if t.strip()}
    qual = load_qual(args.qual)

    rows = []
    for tk in sorted(ydf["YAHOO Ticker"].unique()):
        res = score_ticker(tk, ydf, bdf, caps.get(tk, np.nan),
                           is_fin=bool(fins.get(tk, False)),
                           decade=tk in decade_set or (tk in qual and qual[tk][2]),
                           tracker_price=pxs.get(tk, np.nan))
        if res:
            if tk in qual:
                q, status, dec = qual[tk]
                res["Qual_Score"] = q
                res["Qual_Status"] = status
                res["Total_Score"] = round(res["Quant_Score"] + q, 1)
                res["Suggested_Action"] = suggested_action(res["Total_Score"], res["Decade_Path"], status)
            else:
                res["Qual_Score"] = None
                res["Qual_Status"] = "NO_KB"
                res["Total_Score"] = None
                res["Suggested_Action"] = "BACKFILL" if res["Quant_Score"] >= 40 else ""
            rows.append(res)

    out = pd.DataFrame(rows).sort_values(["Cap_Category", "Total_Score", "Quant_Score"],
                                         ascending=[True, False, False])
    fn = os.path.join(args.out, f"quant_scores_{date.today().isoformat()}.csv")
    out.to_csv(fn, index=False)
    print(f"SCORING_VERSION {SCORING_VERSION} | {len(out)} tickers | qual-merged: {sum(out['Qual_Score'].notna())} -> {fn}")

if __name__ == "__main__":
    main()
