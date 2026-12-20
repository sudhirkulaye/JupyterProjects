"""Price and volume from MySQL (read only), NIFTY 50, and NSE sector indices from IndexData CSVs.

Adjustment: close_price is split/bonus adjusted in the DB; open/high/low/last and volume may still be raw
before an event (see split_bonus ohlc_catchup). A row whose range does not bracket its close is rescaled by
close/last_price (last_price is the raw close), and its volume by the inverse.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "DataBaseAccess"))
import db_config  # noqa: E402


def _query(sql, params=None):
    conn = db_config.get_connection()
    try:
        cur = conn.cursor()
        cur.execute(sql, params or ())
        cols = [d[0] for d in cur.description]
        return pd.DataFrame(list(cur.fetchall()), columns=cols)
    finally:
        conn.close()


def load_universe():
    u = _query("""select ticker, nse_code, bse_code, ticker_old, short_name, name, is_nifty50, is_nse100,
                  is_nse200, is_nse500, is_bse500, is_fno, marketcap, marketcap_rank, subindustryid, bse_industry
                  from stock_universe""")
    for c in ("marketcap",):
        u[c] = pd.to_numeric(u[c], errors="coerce")
    s = _query("select subindustryid, sector_name_display, industry_name_display, sub_industry_name_display from subindustry") \
        if _has_cols("subindustry", ["sector_name_display"]) else None
    if s is not None:
        u = u.merge(s, on="subindustryid", how="left")
    return u


def _has_cols(table, cols):
    have = set(_query(f"show columns from {table}")["Field"])
    return all(c in have for c in cols)


def load_prices(tickers, start=C.PRICE_START):
    """Daily OHLCV for stock_universe tickers -> long DataFrame [ticker,date,open,high,low,close,volume,value]."""
    u = load_universe().set_index("ticker")
    nse_map, bse_map = {}, {}
    for t in tickers:
        if t not in u.index:
            continue
        r = u.loc[t]
        codes = [c for c in (r.nse_code, r.ticker_old) if isinstance(c, str) and c and not c.isdigit()]
        for c in codes:
            nse_map.setdefault(c, t)
        if isinstance(r.bse_code, str) and r.bse_code:
            bse_map[r.bse_code] = t
        if t.isdigit():
            bse_map.setdefault(t, t)
    frames = []
    syms = list(nse_map)
    for i in range(0, len(syms), 300):
        chunk = syms[i:i + 300]
        ph = ",".join(["%s"] * len(chunk))
        df = _query(f"""select nse_ticker sym, date, series, open_price open, high_price high, low_price low,
                        close_price close, last_price last, total_traded_quantity volume, total_traded_value value
                        from nse_price_history where date >= %s and series in ('EQ','BE','BZ','SM','ST')
                        and nse_ticker in ({ph})""", [start] + chunk)
        frames.append(df)
    nse = pd.concat(frames, ignore_index=True)
    nse["ticker"] = nse["sym"].map(nse_map)
    nse["src"] = "NSE"
    # BSE only where the stock has no NSE rows at all
    have = set(nse["ticker"].unique())
    need = {b: t for b, t in bse_map.items() if t not in have}
    if need:
        codes = list(need)
        frames = []
        for i in range(0, len(codes), 300):
            chunk = codes[i:i + 300]
            ph = ",".join(["%s"] * len(chunk))
            frames.append(_query(f"""select bse_ticker sym, date, open_price open, high_price high, low_price low,
                        close_price close, last_price last, total_traded_quantity volume, total_traded_value value
                        from bse_price_history where date >= %s and bse_ticker in ({ph})""", [start] + chunk))
        bse = pd.concat(frames, ignore_index=True)
        bse["ticker"] = bse["sym"].map(need)
        bse["src"] = "BSE"
        nse = pd.concat([nse, bse], ignore_index=True)
    df = nse
    for c in ("open", "high", "low", "close", "last", "volume", "value"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df["date"] = pd.to_datetime(df["date"])
    # one row per ticker-date: the most traded series/symbol
    df = df.sort_values(["ticker", "date", "volume"]).drop_duplicates(["ticker", "date"], keep="last")
    df = _fix_ohl(df)
    return df[["ticker", "date", "open", "high", "low", "close", "volume", "value", "src"]].reset_index(drop=True)


def _fix_ohl(df):
    bad = (df["low"] > df["close"] * 1.02) | (df["high"] < df["close"] * 0.98)
    f = (df["close"] / df["last"]).where(bad & (df["last"] > 0), 1.0)
    for c in ("open", "high", "low"):
        df[c] = df[c] * f
    df["volume"] = df["volume"] / f
    df["high"] = df[["high", "close", "open"]].max(axis=1)
    df["low"] = df[["low", "close", "open"]].min(axis=1)
    return df


def load_nifty(start="2015-01-01"):
    d = _query("select date, value from index_valuation where ticker='NIFTY' and date >= %s order by date", [start])
    d["date"] = pd.to_datetime(d["date"])
    d["close"] = pd.to_numeric(d["value"]).astype(float)
    return d.set_index("date")["close"]


def load_sector_indices():
    """Wide frame of NSE index closes (columns = index names) from ind_close_all_DDMMYYYY.csv files."""
    rows = []
    for f in C.INDEX_DIR.glob("ind_close_all_*.csv"):
        try:
            d = pd.read_csv(f, usecols=[0, 1, 5])
        except Exception:
            continue
        d.columns = ["index", "date", "close"]
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    d["date"] = pd.to_datetime(d["date"], format="%d-%m-%Y", errors="coerce")
    d["close"] = pd.to_numeric(d["close"], errors="coerce")
    d = d.dropna().drop_duplicates(["index", "date"])
    return d.pivot(index="date", columns="index", values="close").sort_index()


def cache(name, builder, rebuild=False):
    p = C.DATA / f"{name}.pkl"
    if p.exists() and not rebuild:
        return pd.read_pickle(p)
    obj = builder()
    pd.to_pickle(obj, p)
    return obj
