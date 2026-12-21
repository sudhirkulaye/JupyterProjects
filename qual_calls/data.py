"""Load and refresh the inputs (all read only at source).

- Insight rows: AnalystVeiwInsight.xlsx sheets 'MOSL Emails', 'Ambit Emails' (Sudhir's critical-factor summaries,
  one row per note), 'ConsolidatedView' (one row per stock, both brokers' consolidated views + price returns).
- Broker events with lead analyst: rebuilt from AnalystViewTracker.xlsx [AnalystsReco] with quant_calls.brokers.
- Consensus (Yahoo weekly), result dates, universe, fundamentals: quant_calls caches.
- Prices: quant cache, topped up from MySQL for days after the cache (so daily runs see today's close).
"""
import json
from datetime import datetime

import numpy as np
import pandas as pd

import qconfig as Q

Q.use_quant()


def _state():
    if Q.STATE.exists():
        return json.loads(Q.STATE.read_text())
    return {}


def save_state(**kw):
    s = _state()
    s.update(kw)
    Q.STATE.write_text(json.dumps(s, indent=2, default=str))


def get_state(key, default=None):
    return _state().get(key, default)


# ---------------------------------------------------------------- insight rows
def load_insight():
    """All MOSL/AMBIT note rows -> [broker, ticker, date, name, theme, factors, mcap, cmp, row]."""
    frames = []
    for sheet, broker in (("MOSL Emails", "MOSL"), ("Ambit Emails", "AMBIT")):
        d = pd.read_excel(Q.INSIGHT, sheet_name=sheet)
        d.columns = [str(c).strip() for c in d.columns]
        d = d.rename(columns={"Ticker": "ticker", "Date": "date", "Name": "name", "Category / Theme": "theme",
                              "Critical Factors": "factors", "Mcap": "mcap", "CMP": "cmp"})
        d["row"] = d.index + 2                       # Excel row number
        d["broker"] = broker
        d["date"] = pd.to_datetime(d["date"], errors="coerce")
        d["ticker"] = d["ticker"].astype(str).str.strip()
        frames.append(d[["broker", "ticker", "date", "name", "theme", "factors", "mcap", "cmp", "row"]])
    a = pd.concat(frames, ignore_index=True).dropna(subset=["date"])
    a["kind"] = np.select([a["ticker"].str.lower().isin(["strategy", "economy", "macro"]),
                           a["ticker"].str.lower().isin(["industry", "sector"])], ["MACRO", "SECTOR"], "STOCK")
    return a.sort_values(["date", "broker", "row"]).reset_index(drop=True)


def load_consolidated():
    d = pd.read_excel(Q.INSIGHT, sheet_name="ConsolidatedView")
    d.columns = [str(c).strip() for c in d.columns]
    d = d.rename(columns={c: c for c in d.columns})
    keep = [c for c in d.columns if not c.startswith("Unnamed")]
    d = d[keep]
    d = d[d["Ticker"].notna()].copy()
    d["Ticker"] = d["Ticker"].astype(str).str.strip()
    view_cols = [c for c in d.columns if "Consolidated View" in c]
    ren = {"Ticker": "ticker", "Stock": "stock", "Industry": "industry", "Sub-Industry": "sub_industry"}
    for c in view_cols:
        ren[c] = "ambit_view" if c.upper().startswith("AMBIT") else ("mosl_view" if c.upper().startswith("MOSL") else c)
    return d.rename(columns=ren)


# ---------------------------------------------------------------- quant caches
def qload(name):
    return pd.read_pickle(Q.QDATA / f"{name}.pkl")


def broker_events(fresh=True):
    """Broker report events (one per report) with lead analyst and change vs the same broker's prior report."""
    if fresh:
        import brokers  # quant_calls
        ev = brokers.events(brokers.load_reports())
        ev.to_pickle(Q.DATA / "broker_events.pkl")
        return ev
    p = Q.DATA / "broker_events.pkl"
    return pd.read_pickle(p) if p.exists() else qload("broker_events")


def prices(top_up=True):
    """Quant price cache + any newer days from MySQL (for the tickers in the cache)."""
    px = qload("prices")
    own = Q.DATA / "prices_topup.pkl"
    if top_up:
        last = px["date"].max()
        try:
            import prices as qp  # quant_calls
            tick = sorted(px["ticker"].unique())
            new = qp.load_prices(tick, start=(last + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
            new = new[new["date"] > last]
            if len(new):
                new.to_pickle(own)
            elif own.exists():
                own.unlink()
        except Exception as e:  # database not reachable: run on the cache
            print(f"  price top-up skipped: {e}")
    if own.exists():
        t = pd.read_pickle(own)
        px = pd.concat([px, t[t["date"] > px["date"].max()]], ignore_index=True)
    return px


def nifty():
    return qload("nifty")


def consensus():
    """Weekly consensus panel (TP, EPS FY1/FY2, revisions, fwd P/E) per ticker-week."""
    return qload("panel_consensus_plus")


def consensus_by_fy():
    return qload("consensus_clean")


def result_dates():
    return qload("result_dates")


def universe():
    return qload("universe")


def fundamentals():
    return qload("fundamentals")


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M")
