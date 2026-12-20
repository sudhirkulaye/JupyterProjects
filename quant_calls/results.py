"""Result dates (ResultTracker.xlsx) and quarterly fundamentals (Screener workbooks, Data Sheet), read only.
The database is not used for fundamentals (Sudhir's rule)."""
import re

import numpy as np
import openpyxl
import pandas as pd

import config as C


def quarter_end(fyq):
    m = re.match(r"FY(\d\d)Q(\d)", fyq)
    fy, q = 2000 + int(m.group(1)), int(m.group(2))
    return pd.Timestamp({1: f"{fy-1}-06-30", 2: f"{fy-1}-09-30", 3: f"{fy-1}-12-31", 4: f"{fy}-03-31"}[q])


def result_dates():
    wb = openpyxl.load_workbook(C.RESULT_TRACKER, read_only=True, data_only=True)
    rows = []
    for ws in wb.worksheets:
        if not re.match(r"FY\d\dQ\d$", ws.title):
            continue
        it = ws.iter_rows(values_only=True)
        next(it)
        head = [str(h).strip() if h is not None else "" for h in next(it)]
        try:
            i_d, i_s = head.index("Date"), head.index("Stock")
        except ValueError:
            continue
        i_rp = head.index("Result Price") if "Result Price" in head else None
        for r in it:
            if r[i_s] and r[i_d]:
                rows.append(dict(ticker=str(r[i_s]).strip().upper(), quarter=ws.title,
                                 result_date=pd.to_datetime(r[i_d], errors="coerce"),
                                 result_price=r[i_rp] if i_rp is not None else None))
    d = pd.DataFrame(rows).dropna(subset=["result_date"])
    return d.sort_values("result_date").drop_duplicates(["ticker", "quarter"], keep="first")


def latest_workbooks():
    """ticker -> newest Screener workbook path (folders named yyyyQn, newest first)."""
    folders = sorted([p for p in C.QR.iterdir() if p.is_dir() and re.match(r"\d{4}Q\d$", p.name)], reverse=True)
    out = {}
    for f in folders:
        for x in f.glob("*_*.xlsx"):
            if x.name.startswith("~$"):
                continue
            t = x.stem.rsplit("_", 1)[0].upper()
            out.setdefault(t, x)
    return out


def read_quarters(path):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if "Data Sheet" not in wb.sheetnames:
        return None
    ws = wb["Data Sheet"]
    rows = {}
    meta = {}
    for r in ws.iter_rows(min_row=1, max_row=95, max_col=11, values_only=True):
        k = str(r[0]).strip() if r[0] is not None else ""
        if k in ("Number of shares", "Current Price", "Market Capitalization", "Face Value"):
            meta[k] = r[1]
        if k:
            rows.setdefault(k, []).append(list(r[1:]))
    wb.close()
    # the quarterly block is the second "Report Date" row (after PROFIT & LOSS annual block)
    rd = rows.get("Report Date", [])
    if len(rd) < 2:
        return None
    qdates = rd[1]
    def q(name):
        v = rows.get(name, [])
        # quarterly rows appear after the annual ones; take the occurrence that follows the annual block
        return v[1] if len(v) > 1 else (v[0] if v else [None] * 10)
    df = pd.DataFrame({"qdate": qdates, "sales": q("Sales"), "expenses": rows.get("Expenses", [[None] * 10])[0],
                       "other_income": q("Other Income"), "depreciation": q("Depreciation"),
                       "interest": q("Interest"), "pbt": q("Profit before tax"), "tax": q("Tax"),
                       "pat": q("Net profit"), "op_profit": rows.get("Operating Profit", [[None] * 10])[0]})
    df = df.dropna(subset=["qdate"])
    df["qdate"] = pd.to_datetime(df["qdate"], errors="coerce")
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["shares_cr"] = pd.to_numeric(meta.get("Number of shares"), errors="coerce")
    return df


def fundamentals():
    wbs = latest_workbooks()
    out = []
    for t, p in wbs.items():
        try:
            d = read_quarters(p)
        except Exception:
            d = None
        if d is None or d.empty:
            continue
        d["ticker"] = t
        d["source_file"] = p.name
        out.append(d)
    f = pd.concat(out, ignore_index=True).sort_values(["ticker", "qdate"])
    g = f.groupby("ticker")
    f["opm"] = f["op_profit"] / f["sales"]
    f["sales_yoy"] = f["sales"] / g["sales"].shift(4) - 1
    f["pat_yoy"] = np.where(g["pat"].shift(4) > 0, f["pat"] / g["pat"].shift(4) - 1, np.nan)
    f["opm_yoy"] = f["opm"] - g["opm"].shift(4)
    f["sales_yoy_prev"] = g["sales_yoy"].shift(1)
    f["sales_accel"] = f["sales_yoy"] - f["sales_yoy_prev"]
    f["ttm_pat"] = g["pat"].rolling(4).sum().reset_index(level=0, drop=True)
    f["ttm_sales"] = g["sales"].rolling(4).sum().reset_index(level=0, drop=True)
    return f
