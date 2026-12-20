"""Broker reports from AnalystViewTracker.xlsx [AnalystsReco] (read only) -> one event row per report with the
change versus the same broker's previous report on that stock: rating move, TP move, EPS/revenue revisions
(matched by fiscal year), lead-analyst change. Per-share values in the sheet are already split/bonus adjusted
(Adj. Factor column, split_bonus)."""
import re

import numpy as np
import pandas as pd

import config as C

RECO = {"strong buy": 2, "buy": 2, "outperform": 1, "add": 1, "accumulate": 1, "neutral": 0, "hold": 0,
        "reduce": -1, "underperform": -1, "sell": -2}


def base_fy(quarter):
    q = str(quarter).split("_")[0]
    m = re.match(r"FY(\d\d)Q(\d)", q)
    if not m:
        return np.nan
    fy = 2000 + int(m.group(1))
    return fy if m.group(2) == "4" else fy - 1


def lead(names):
    if not isinstance(names, str) or not names.strip():
        return ""
    first = re.split(r"[;|]", names)[0]
    return re.sub(r",?\s*CFA\b", "", first).strip().title()


def load_reports():
    a = pd.read_excel(C.TRACKER, "AnalystsReco")
    a = a.rename(columns={"Ticker": "ticker", "Quarter": "quarter", "Date": "date", "Price": "price",
                          "Broker": "broker", "Reco": "reco", "Target": "tp", "Analysts Name": "analysts",
                          "Rev. Y1": "rev_y1", "Rev. Y2": "rev_y2", "EPS Y1": "eps_y1", "EPS Y2": "eps_y2",
                          "Rev Y0": "rev_y0", "EPS Y0": "eps_y0", "EPS Y3": "eps_y3", "Rev. Y3": "rev_y3",
                          "EBITDA% Y1": "mgn_y1", "EBITDA% Y2": "mgn_y2", "Fwd Multiple": "fwd_multiple",
                          "Report File": "report_file", "Mcap (Cr)": "mcap"})
    a["ticker"] = a["ticker"].astype(str).str.strip().str.upper()
    a["date"] = pd.to_datetime(a["date"], errors="coerce")
    a = a.dropna(subset=["date"])
    a["broker"] = a["broker"].astype(str).str.strip().str.upper()
    a["reco_n"] = a["reco"].astype(str).str.strip().str.lower().map(RECO)
    a["fy0"] = a["quarter"].map(base_fy)
    a["company_update"] = a["quarter"].astype(str).str.endswith("_CU")
    a["lead_analyst"] = a["analysts"].map(lead)
    for c in ("price", "tp", "rev_y0", "rev_y1", "rev_y2", "rev_y3", "eps_y0", "eps_y1", "eps_y2", "eps_y3",
              "mgn_y1", "mgn_y2", "mcap"):
        a[c] = pd.to_numeric(a[c], errors="coerce")
    a["upside"] = a["tp"] / a["price"] - 1
    keep = ["ticker", "quarter", "date", "broker", "reco", "reco_n", "tp", "price", "upside", "mcap", "fy0",
            "eps_y0", "eps_y1", "eps_y2", "eps_y3", "rev_y0", "rev_y1", "rev_y2", "rev_y3", "mgn_y1", "mgn_y2",
            "fwd_multiple", "analysts", "lead_analyst", "company_update", "report_file"]
    return a[keep].sort_values(["ticker", "broker", "date"]).reset_index(drop=True)


def _by_fy(r, kind):
    out = {}
    if not np.isfinite(r["fy0"]):
        return out
    for i in range(0, 4):
        v = r.get(f"{kind}_y{i}")
        if v is not None and np.isfinite(v):
            out[int(r["fy0"]) + i] = v
    return out


def events(rep):
    """Add previous-report comparisons per ticker+broker."""
    rows = []
    for (t, b), g in rep.groupby(["ticker", "broker"]):
        prev = None
        for _, r in g.iterrows():
            e = r.to_dict()
            e.update(prev_date=pd.NaT, reco_chg=np.nan, tp_chg=np.nan, eps_rev=np.nan, rev_rev=np.nan,
                     analyst_change=False, first_seen=prev is None, gap_days=np.nan)
            if prev is not None:
                e["prev_date"] = prev["date"]
                e["gap_days"] = (r["date"] - prev["date"]).days
                if np.isfinite(r["reco_n"]) and np.isfinite(prev["reco_n"]):
                    e["reco_chg"] = r["reco_n"] - prev["reco_n"]
                if r["tp"] > 0 and prev["tp"] > 0:
                    e["tp_chg"] = r["tp"] / prev["tp"] - 1
                for kind in ("eps", "rev"):
                    cur, old = _by_fy(r, kind), _by_fy(prev, kind)
                    common = [fy for fy in cur if fy in old and fy > r["fy0"] and old[fy] and cur[fy] * old[fy] > 0]
                    if common:
                        ch = np.mean([cur[fy] / old[fy] - 1 for fy in common])
                        e[f"{kind}_rev"] = ch if abs(ch) < 1.0 else np.nan
                e["analyst_change"] = bool(r["lead_analyst"] and prev["lead_analyst"]
                                           and r["lead_analyst"] != prev["lead_analyst"])
            rows.append(e)
            prev = r
    ev = pd.DataFrame(rows)
    ev["event"] = np.select(
        [ev["reco_chg"] > 0, ev["reco_chg"] < 0,
         ev["first_seen"] & (ev["date"] >= ev["date"].min() + pd.Timedelta(days=120))],
        ["UPGRADE", "DOWNGRADE", "INITIATION"], default="UPDATE")
    return ev
