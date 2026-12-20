"""Internet data from NSE archives, kept under QuantCalls\\external (only missing days are fetched):

- delivery_YYYY.csv  : daily delivery quantity and % per EQ/BE symbol   (sec_bhavdata_full_DDMMYYYY.csv)
- fo_YYYY.csv        : daily per-underlying futures OI, OI change, near-month basis, option put/call OI
                       (UDiFF F&O bhavcopy)
- fo_lots_YYYYMMDD.csv: the current F&O list with lot sizes (fo_mktlots.csv), one copy per download day

Delivery % and OI are daily series: NSE keeps the archives, so a monthly catch-up run is enough
(nothing needs downloading every day).
"""
import io
import subprocess
import time
import zipfile
from pathlib import Path

import pandas as pd

import config as C

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
CURL = r"C:\Windows\System32\curl.exe"


def _get(url):
    r = subprocess.run([CURL, "-s", "-L", "-A", UA, "-H", "Referer: https://www.nseindia.com/", "-w", "\n%{http_code}",
                        url], capture_output=True, timeout=60)
    body, _, code = r.stdout.rpartition(b"\n")
    return (body if code.strip() == b"200" and len(body) > 1000 else None)


def _done(path, col="date"):
    if not path.exists():
        return set()
    return set(pd.read_csv(path, usecols=[col])[col].astype(str))


def _append(path, df):
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def delivery_day(d):
    b = _get(f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{d:%d%m%Y}.csv")
    if b is None:
        return None
    x = pd.read_csv(io.BytesIO(b), skipinitialspace=True)
    x.columns = [c.strip() for c in x.columns]
    x = x[x["SERIES"].astype(str).str.strip().isin(["EQ", "BE"])]
    out = pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "symbol": x["SYMBOL"].str.strip(),
                        "series": x["SERIES"].str.strip(), "close": x["CLOSE_PRICE"],
                        "volume": x["TTL_TRD_QNTY"], "turnover_lacs": x["TURNOVER_LACS"],
                        "trades": x["NO_OF_TRADES"],
                        "deliv_qty": pd.to_numeric(x["DELIV_QTY"], errors="coerce"),
                        "deliv_per": pd.to_numeric(x["DELIV_PER"], errors="coerce")})
    return out


def fo_day(d):
    b = _get(f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip")
    if b is None:
        return None
    z = zipfile.ZipFile(io.BytesIO(b))
    x = pd.read_csv(z.open(z.namelist()[0]))
    x["XpryDt"] = pd.to_datetime(x["XpryDt"])
    fut = x[x["FinInstrmTp"].isin(["STF", "IDF"])]
    opt = x[x["FinInstrmTp"].isin(["STO", "IDO"])]
    g = fut.groupby("TckrSymb")
    near = fut.sort_values("XpryDt").groupby("TckrSymb").first()
    res = pd.DataFrame({"fut_oi": g["OpnIntrst"].sum(), "fut_oi_chg": g["ChngInOpnIntrst"].sum(),
                        "fut_vol": g["TtlTradgVol"].sum(), "near_close": near["ClsPric"],
                        "underlying": near["UndrlygPric"], "near_expiry": near["XpryDt"].dt.strftime("%Y-%m-%d")})
    po = opt[opt["OptnTp"] == "PE"].groupby("TckrSymb")["OpnIntrst"].sum()
    co = opt[opt["OptnTp"] == "CE"].groupby("TckrSymb")["OpnIntrst"].sum()
    res["put_oi"], res["call_oi"] = po, co
    res = res.reset_index().rename(columns={"TckrSymb": "symbol"})
    res.insert(0, "date", d.strftime("%Y-%m-%d"))
    return res


def fo_lots():
    b = _get("https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv")
    if b is None:
        return None
    x = pd.read_csv(io.BytesIO(b))
    x.columns = [c.strip() for c in x.columns]
    x = x.apply(lambda s: s.str.strip() if s.dtype == object else s)
    p = C.EXTERNAL / f"fo_lots_{pd.Timestamp.today():%Y%m%d}.csv"
    x.to_csv(p, index=False)
    return x


def catch_up(days, pause=0.4, log=print):
    """days: iterable of Timestamps (trading days). Fetch whatever is missing."""
    got = {"delivery": 0, "fo": 0, "missing": []}
    by_year = {}
    for d in days:
        by_year.setdefault(d.year, []).append(d)
    for y, ds in by_year.items():
        pdl, pfo = C.EXTERNAL / f"delivery_{y}.csv", C.EXTERNAL / f"fo_{y}.csv"
        have_d, have_f = _done(pdl), _done(pfo)
        for d in ds:
            k = d.strftime("%Y-%m-%d")
            if k not in have_d:
                x = delivery_day(d)
                if x is not None:
                    _append(pdl, x); got["delivery"] += 1
                else:
                    got["missing"].append(("delivery", k))
                time.sleep(pause)
            if k not in have_f:
                x = fo_day(d)
                if x is not None:
                    _append(pfo, x); got["fo"] += 1
                else:
                    got["missing"].append(("fo", k))
                time.sleep(pause)
        log(f"{y}: delivery +{got['delivery']}, fo +{got['fo']}")
    return got


def load(kind, start=None):
    fs = sorted(C.EXTERNAL.glob(f"{kind}_20*.csv"))
    if not fs:
        return pd.DataFrame()
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d["date"] = pd.to_datetime(d["date"])
    if start is not None:
        d = d[d["date"] >= pd.Timestamp(start)]
    return d.drop_duplicates(["date", "symbol"] + (["series"] if "series" in d.columns else []))


# ---- shareholding (promoter / public %, quarterly) ------------------------------------------------------------
def _nse_session():
    import requests
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept": "application/json,text/html", "Accept-Language": "en-US,en;q=0.9"})
    s.get("https://www.nseindia.com/companies-listing/corporate-filings-shareholding-pattern", timeout=20)
    return s


def shareholding(symbols, pause=0.6, refresh_days=20, log=print):
    """Promoter and public holding history per symbol (NSE corporate-share-holdings-master) ->
    external/shareholding.csv. A symbol is re-fetched only if its newest fetch is older than refresh_days.
    The XBRL link of each filing is kept so FII/DII detail can be parsed later for chosen stocks."""
    p = C.EXTERNAL / "shareholding.csv"
    old = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["symbol", "fetched"])
    fresh = set()
    if len(old):
        f = old.groupby("symbol")["fetched"].max()
        fresh = set(f[pd.to_datetime(f) > pd.Timestamp.today() - pd.Timedelta(days=refresh_days)].index)
    todo = [s for s in symbols if s not in fresh]
    s = _nse_session()
    rows, n = [], 0
    for sym in todo:
        try:
            r = s.get(f"https://www.nseindia.com/api/corporate-share-holdings-master?index=equities&symbol={sym}",
                      timeout=20)
            if r.status_code == 401 or r.status_code == 403:
                s = _nse_session()
                r = s.get(f"https://www.nseindia.com/api/corporate-share-holdings-master?index=equities&symbol={sym}",
                          timeout=20)
            j = r.json() if r.status_code == 200 else []
        except Exception:
            j = []
        for x in j:
            rows.append(dict(symbol=sym, qdate=x.get("date"), promoter=x.get("pr_and_prgrp"),
                             public=x.get("public_val"), submitted=x.get("submissionDate"),
                             revised=x.get("revisedData"), xbrl=x.get("xbrl"),
                             fetched=pd.Timestamp.today().strftime("%Y-%m-%d")))
        n += 1
        if n % 100 == 0:
            log(f"shareholding {n}/{len(todo)}")
        time.sleep(pause)
    new = pd.DataFrame(rows)
    if len(new):
        keep = old[~old["symbol"].isin(new["symbol"].unique())] if len(old) else old
        out = pd.concat([keep, new], ignore_index=True)
        out.to_csv(p, index=False)
    return len(todo), len(rows)


def load_shareholding():
    p = C.EXTERNAL / "shareholding.csv"
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_csv(p)
    d["qdate"] = pd.to_datetime(d["qdate"], format="%d-%b-%Y", errors="coerce")
    d["submitted"] = pd.to_datetime(d["submitted"], format="%d-%b-%Y", errors="coerce")
    for c in ("promoter", "public"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.dropna(subset=["qdate"]).sort_values(["symbol", "qdate"]).drop_duplicates(["symbol", "qdate"], keep="last")
