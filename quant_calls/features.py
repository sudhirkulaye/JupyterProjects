"""Technical features and forward outcomes from the adjusted daily prices.

All features at date t use data up to and including t. Forward outcomes start from the NEXT trading day's close
(a Saturday review can only act on Monday), so backtests do not peek.
"""
import numpy as np
import pandas as pd

import config as C


def _rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def wide(px, col):
    return px.pivot(index="date", columns="ticker", values=col).sort_index()


def technicals(px, nifty):
    """Returns dict of wide frames (date x ticker)."""
    c, h, l, v = (wide(px, k) for k in ("close", "high", "low", "value"))
    c = c.ffill(limit=5)
    nif = nifty.reindex(c.index).ffill()
    f = {}
    for n in (5, 20, 60, 120, 250):
        f[f"ret_{n}"] = c / c.shift(n) - 1
    for n in (20, 50, 200):
        f[f"dist_sma{n}"] = c / c.rolling(n, min_periods=int(n * 0.8)).mean() - 1
    ema20, ema50 = c.ewm(span=20, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()
    f["ema20_50"] = ema20 / ema50 - 1
    sma50, sma200 = c.rolling(50, min_periods=40).mean(), c.rolling(200, min_periods=160).mean()
    f["golden"] = (sma50 > sma200).astype(float).where(sma200.notna())
    f["sma200_slope"] = sma200 / sma200.shift(20) - 1
    hi250 = h.rolling(250, min_periods=120).max()
    lo250 = l.rolling(250, min_periods=120).min()
    f["off_52w_high"] = c / hi250 - 1
    f["above_52w_low"] = c / lo250 - 1
    hi55 = h.shift(1).rolling(55, min_periods=40).max()
    lo55 = l.shift(1).rolling(55, min_periods=40).min()
    f["breakout55"] = (c > hi55).astype(float).where(hi55.notna())
    f["breakdown55"] = (c < lo55).astype(float).where(lo55.notna())
    f["rsi14"] = c.apply(_rsi)
    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()]).groupby(level=0).max()
    tr = tr.reindex(c.index)
    f["atr_pct"] = tr.rolling(14, min_periods=10).mean() / c
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std()
    f["boll_b"] = (c - (m20 - 2 * s20)) / (4 * s20)
    f["boll_width"] = 4 * s20 / m20
    f["boll_squeeze"] = f["boll_width"] / f["boll_width"].rolling(120, min_periods=60).quantile(0.2) - 1
    f["vol_ratio"] = v.rolling(10, min_periods=7).mean() / v.rolling(60, min_periods=40).mean()
    f["liq_cr"] = v.rolling(60, min_periods=40).median() / 1e7       # median daily traded value, Rs crore
    r = c.pct_change()
    f["vol60"] = r.rolling(60, min_periods=40).std() * np.sqrt(250)
    for n in (60, 120):
        f[f"rs_{n}"] = (c / c.shift(n)).div(nif / nif.shift(n), axis=0) - 1
    # distance to resistance (highest high of the last 120 days excluding the last 5) and support
    res = h.shift(5).rolling(115, min_periods=80).max()
    sup = l.shift(5).rolling(115, min_periods=80).min()
    f["to_resistance"] = res / c - 1
    f["to_support"] = c / sup - 1
    # up-volume share over 20 days: value traded on up days / all value
    upv = v.where(r > 0, 0).rolling(20, min_periods=15).sum()
    f["up_vol_share"] = upv / v.rolling(20, min_periods=15).sum()
    return f


def forward(px, nifty, horizons=(20, 40, 60, 120, 250)):
    """Forward returns from next-day close; and trade/invest rule outcomes (first touch, using high/low)."""
    c, h, l = (wide(px, k).ffill(limit=5) for k in ("close", "high", "low"))
    nif = nifty.reindex(c.index).ffill()
    entry = c.shift(-1)
    nentry = nif.shift(-1)
    out = {}
    for n in horizons:
        out[f"fwd_{n}"] = c.shift(-1 - n) / entry - 1
        nr = nif.shift(-1 - n) / nentry - 1
        out[f"xs_{n}"] = out[f"fwd_{n}"].sub(nr, axis=0)
    return out


def rule_outcomes(px, dates, tickers=None, rules=None):
    """For each (date, ticker): first-touch outcome of LONG and SHORT trades and LONG investments.
    Returns long DataFrame: date, ticker, trade_long, trade_short, inv_long (+1 success, -1 stop, 0 expired, NaN
    not enough future), with day of exit and return at exit."""
    rules = rules or {"trade": C.TRADE, "inv": C.INVEST}
    c, h, l = (wide(px, k).ffill(limit=5) for k in ("close", "high", "low"))
    if tickers is not None:
        cols = [t for t in tickers if t in c.columns]
        c, h, l = c[cols], h[cols], l[cols]
    idx = c.index
    rows = []
    C_, H_, L_ = c.values, h.values, l.values
    for d in dates:
        if d not in idx:
            continue
        i = idx.get_loc(d) + 1                       # entry next trading day close
        if i >= len(idx):
            continue
        e = C_[i]
        rec = {"date": d}
        for name, rule, side in (("trade_long", rules["trade"], 1), ("trade_short", rules["trade"], -1),
                                 ("inv_long", rules["inv"], 1)):
            n = rule["max_days"]
            hh, ll, cc = H_[i + 1:i + 1 + n], L_[i + 1:i + 1 + n], C_[i + 1:i + 1 + n]
            enough = len(cc) >= n
            if side == 1:
                up = hh >= e * (1 + rule["target"])
                dn = ll <= e * (1 - rule["stop"])
            else:
                up = ll <= e * (1 - rule["target"])
                dn = hh >= e * (1 + rule["stop"])
            fu = np.where(up.any(axis=0), up.argmax(axis=0), 10**6)
            fd = np.where(dn.any(axis=0), dn.argmax(axis=0), 10**6)
            res = np.where((fu < fd) & (fu < 10**6), 1.0, np.where(fd < 10**6, -1.0, 0.0))
            # a day that touches both is counted as a stop (conservative)
            res = np.where((fu == fd) & (fu < 10**6), -1.0, res)
            if not enough:
                res = np.where(res == 0, np.nan, res)    # still open: unknown unless already resolved
            rec[name] = res
            rec[name + "_day"] = np.minimum(fu, fd).astype(float)
        for j, t in enumerate(c.columns):
            if not np.isfinite(e[j]):
                continue
            rows.append({"date": d, "ticker": t, **{k: (v[j] if isinstance(v, np.ndarray) else v)
                                                     for k, v in rec.items() if k != "date"}})
    return pd.DataFrame(rows)


def panel(frames, dates, tickers=None):
    """Sample wide frames at the given dates -> long DataFrame [date, ticker, feature...]."""
    parts = []
    for k, w in frames.items():
        s = w.reindex(pd.DatetimeIndex(dates), method="ffill")
        if tickers is not None:
            s = s.reindex(columns=tickers)
        parts.append(s.stack(dropna=False).rename(k))
    p = pd.concat(parts, axis=1)
    p.index.names = ["date", "ticker"]
    return p.reset_index()
