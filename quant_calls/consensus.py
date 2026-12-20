"""Yahoo consensus: read the weekly CSVs (read only), put every row on the DB's split/bonus-adjusted price
basis, flag data issues, and build week-on-week revision features.

Output (DATA/consensus_clean.pkl): one row per ticker, date, fin_year with adjusted tp/eps/rev and flags.
Output (DATA/consensus_weekly.pkl): one row per ticker, date with revision features.
"""
import glob
import re

import numpy as np
import pandas as pd

import config as C

RATIOS = np.array([1/10, 1/5, 1/4, 1/3, 1/2, 2/3, 3/4, 4/5, 5/6, 6/7, 9/10, 10/11])


def read_weekly():
    files = sorted(glob.glob(str(C.WEEKLY / "2*_YahooConsensus.csv")))
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    df = df.rename(columns={"YAHOO Ticker": "ticker", "Date": "date", "FIN Yr": "fy", "TP(Avg)": "tp",
                            "TP(Min)": "tp_min", "TP(Max)": "tp_max", "Rev.(Avg)": "rev", "Rev.(Min)": "rev_min",
                            "Rev.(Max)": "rev_max", "EPS(Avg)": "eps", "EPS(Min)": "eps_min", "EPS(Max)": "eps_max",
                            "#Count": "n", "Year Ago Rev.": "rev_ya", "Year Ago EPS": "eps_ya",
                            "Current Price": "price"})
    keep = ["ticker", "date", "fy", "tp", "tp_min", "tp_max", "rev", "rev_min", "rev_max", "eps", "eps_min",
            "eps_max", "n", "rev_ya", "eps_ya", "price"]
    df = df[keep].copy()
    df["date"] = pd.to_datetime(df["date"])
    for c in keep[3:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ticker"] = df["ticker"].astype(str).str.strip().str.replace(r"\.(NS|BO)$", "", regex=True)
    return df.drop_duplicates(["ticker", "date", "fy"], keep="last")


def _snap(m):
    """Snap a measured price-basis factor to a clean split/bonus ratio (or its inverse); else None."""
    if not np.isfinite(m) or m <= 0:
        return None
    cands = np.concatenate([RATIOS, 1 / RATIOS])
    i = np.argmin(np.abs(np.log(cands) - np.log(m)))
    return cands[i] if abs(np.log(cands[i]) - np.log(m)) < 0.04 else None


def clean(df, px):
    """px: long prices [ticker,date,close] (adjusted). Returns cleaned consensus rows with flag columns."""
    close = px.pivot(index="date", columns="ticker", values="close").sort_index()
    out = []
    for t, g in df.groupby("ticker"):
        g = g.sort_values(["date", "fy"]).copy()
        g["flag"] = ""
        if t not in close.columns:
            g["basis"] = 1.0
            g["flag"] = "no_price"
            out.append(g)
            continue
        s = close[t].dropna()
        dbp = s.reindex(g["date"].unique(), method="ffill")
        g["db_close"] = g["date"].map(dbp)
        ratio = g["db_close"] / g["price"]
        # basis factor per date: 1 when Yahoo price is already on the adjusted basis, else a clean ratio
        basis = {}
        for d, r in ratio.groupby(g["date"]).first().items():
            if not np.isfinite(r):
                basis[d] = (1.0, "no_price")
            elif abs(np.log(r)) < 0.08:
                basis[d] = (1.0, "")
            else:
                sn = _snap(r)
                basis[d] = (sn, "split_adj") if sn is not None else (1.0, "price_mismatch")
        g["basis"] = g["date"].map(lambda d: basis[d][0])
        g["flag"] = g["date"].map(lambda d: basis[d][1])
        for c in ("tp", "tp_min", "tp_max", "eps", "eps_min", "eps_max", "eps_ya", "price"):
            g[c] = g[c] * g["basis"]
        out.append(g)
    df = pd.concat(out, ignore_index=True)
    # EPS that kept the old basis after the price moved to the new one: around a known split/bonus (NSE corporate
    # actions cache of split_bonus) a week-on-week EPS step equal to the event factor. Rescale the earlier weeks.
    ev = corporate_actions()
    df = df.sort_values(["ticker", "fy", "date"]).reset_index(drop=True)
    for (t, fy), idx in df.groupby(["ticker", "fy"]).groups.items():
        evt = ev[ev["symbol"] == t]
        g = df.loc[idx]
        e = g["eps"].values
        dts = g["date"].values
        for k in range(1, len(e)):
            if not (np.isfinite(e[k - 1]) and np.isfinite(e[k]) and e[k - 1] * e[k] > 0):
                continue
            r = e[k] / e[k - 1]
            if abs(np.log(r)) < 0.15:
                continue
            near = evt[(evt["ex_date"] >= pd.Timestamp(dts[k]) - pd.Timedelta(weeks=26)) &
                       (evt["ex_date"] <= pd.Timestamp(dts[k]) + pd.Timedelta(weeks=1))]
            hit = [f for f in near["factor"] if abs(np.log(r) - np.log(f)) < 0.06]
            if hit:
                pos = idx[:k]
                for c in ("eps", "eps_min", "eps_max", "eps_ya"):
                    df.loc[pos, c] = df.loc[pos, c] * hit[0]
                df.loc[pos, "flag"] = (df.loc[pos, "flag"] + ";eps_basis").str.strip(";")
                e = df.loc[idx, "eps"].values
            elif abs(np.log(r)) > 0.35:
                df.loc[idx[k], "flag"] = (str(df.loc[idx[k], "flag"]) + ";eps_jump").strip(";")
    # Yahoo re-labels fiscal years (e.g. ACC 2026-05: last week's FY26/FY27 numbers shown as FY27/FY28)
    df["relabel"] = False
    for t, g in df.groupby("ticker"):
        ds = sorted(g["date"].unique())
        for a, b in zip(ds[:-1], ds[1:]):
            pa = g[g["date"] == a].set_index("fy")["eps"]
            pb = g[g["date"] == b].set_index("fy")["eps"]
            if len(pa) >= 2 and len(pb) >= 2:
                if set(pa.index) != set(pb.index) and sorted(np.round(pa.values, 2)) == sorted(np.round(pb.values, 2)):
                    df.loc[(df["ticker"] == t) & (df["date"] == b), ["relabel"]] = True
    df.loc[df["relabel"], "flag"] += ";fy_relabel"
    # stale: TP and every EPS unchanged for 8+ weeks while the analyst count is unchanged
    df = df.sort_values(["ticker", "fy", "date"])
    key = df["tp"].round(2).astype(str) + "|" + df["eps"].round(2).astype(str)
    run = (key != key.groupby([df["ticker"], df["fy"]]).shift()).groupby([df["ticker"], df["fy"]]).cumsum()
    df["same_weeks"] = df.groupby([df["ticker"], df["fy"], run]).cumcount()
    df.loc[df["same_weeks"] >= 8, "flag"] += ";stale"
    # other sanity flags
    df.loc[(df["tp_min"] > df["tp"]) | (df["tp"] > df["tp_max"]), "flag"] += ";tp_range"
    df.loc[df["n"].fillna(0) < 3, "flag"] += ";few_analysts"
    df["flag"] = df["flag"].str.strip(";")
    return df


def corporate_actions():
    """NSE splits/bonuses (split_bonus cache) -> symbol, ex_date, factor (price multiplier for older rows)."""
    p = C.BIZ / "03DailyData" / "BonusSplitIPO" / "nse_corporate_actions.csv"
    ev = pd.read_csv(p)
    ev["ex_date"] = pd.to_datetime(ev["ex_date"], errors="coerce")

    def fac(s):
        s = str(s).lower()
        m = re.search(r"bonus\s*(\d+)\s*:\s*(\d+)", s)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            return b / (a + b)
        m = re.search(r"from\s*r[se]\.?\s*([\d.]+).*?to\s*r[se]\.?\s*([\d.]+)", s)
        if m and "split" in s:
            return float(m.group(2)) / float(m.group(1))
        return np.nan
    ev["factor"] = ev["subject"].map(fac)
    return ev.dropna(subset=["factor", "ex_date"])[["symbol", "ex_date", "factor"]]


def weekly_features(df):
    """Per ticker-date: TP upside, TP/EPS/Rev revisions over 1/4/8/13 weeks (same fiscal year), analyst count,
    dispersion. Revisions are means over the fiscal years present on both dates; flagged eps_jump rows are dropped."""
    d = df[~df["flag"].str.contains("eps_jump|no_price|price_mismatch", na=False)].copy()
    d = d[d["fy"].str.match(r"FY\d\d$", na=False)]
    dates = sorted(d["date"].unique())
    # the two nearest fiscal years still to be reported: FYnn whose year-end (31 Mar 20nn) is the latest
    # that is not more than ~2 months past the week (results come by end-May)
    d["fy_end"] = pd.to_datetime("20" + d["fy"].str[2:] + "-03-31")
    d = d[(d["fy_end"] >= d["date"] - pd.Timedelta(days=60))]
    d["fy_rank"] = d.groupby(["ticker", "date"])["fy_end"].rank(method="dense")
    d = d[d["fy_rank"] <= 2]
    base = d.groupby(["ticker", "date"]).agg(tp=("tp", "first"), tp_min=("tp_min", "first"),
                                             tp_max=("tp_max", "first"), price=("price", "first"),
                                             n=("n", "max")).reset_index()
    # 12-month forward EPS/Rev blended by time to fiscal year end
    p = d.pivot_table(index=["ticker", "date"], columns="fy_rank", values=["eps", "rev", "fy_end"], aggfunc="first")
    p.columns = [f"{a}{int(b)}" for a, b in p.columns]
    p = p.reset_index()
    m = ((pd.to_datetime(p["fy_end1"]) - p["date"]).dt.days / 365.0).clip(0, 1)
    for v in ("eps", "rev"):
        p[f"{v}_fwd"] = np.where(p[f"{v}2"].notna(), m * p[f"{v}1"] + (1 - m) * p[f"{v}2"], p[f"{v}1"])
    base = base.merge(p[["ticker", "date", "eps1", "eps2", "rev1", "rev2", "eps_fwd", "rev_fwd"]],
                      on=["ticker", "date"], how="left")
    base["tp_upside"] = base["tp"] / base["price"] - 1
    base["tp_disp"] = (base["tp_max"] - base["tp_min"]) / base["tp"]
    base["fwd_pe"] = base["price"] / base["eps_fwd"]
    # revisions on the same fiscal year
    long = d[["ticker", "date", "fy", "eps", "rev"]]
    tp = base.pivot(index="date", columns="ticker", values="tp")
    nn = base.pivot(index="date", columns="ticker", values="n")
    eps = long.pivot_table(index="date", columns=["ticker", "fy"], values="eps")
    rev = long.pivot_table(index="date", columns=["ticker", "fy"], values="rev")
    # a fiscal-year re-label breaks the chain: no revision is measured across it
    rl = df[df["relabel"]].groupby(["date", "ticker"]).size().unstack().reindex(index=tp.index, columns=tp.columns)
    seg = rl.notna().astype(int).cumsum()
    feats = []
    for k in (1, 4, 8, 13):
        same = seg == seg.shift(k)

        def rv(w):
            prev = w.shift(k)
            r = (w - prev) / prev.abs()
            r = r.where((prev.abs() > 0) & (r.abs() < 1.0))     # >100 % in a span = data issue, ignore
            if isinstance(w.columns, pd.MultiIndex):
                ok = same.reindex(columns=w.columns.get_level_values(0)).fillna(False).values
                r = r.where(ok)
                return r.T.groupby(level=0).mean().T
            return r.where(same.reindex(columns=w.columns).fillna(False))
        e = rv(eps).stack().rename(f"eps_rev_{k}w")
        r_ = rv(rev).stack().rename(f"rev_rev_{k}w")
        t_ = rv(tp).stack().rename(f"tp_rev_{k}w")
        n_ = (nn - nn.shift(k)).stack().rename(f"n_chg_{k}w")
        feats += [e, r_, t_, n_]
    f = pd.concat(feats, axis=1).reset_index().rename(columns={"level_0": "date", "level_1": "ticker"})
    if "date" not in f.columns:
        f = f.rename(columns={f.columns[0]: "date", f.columns[1]: "ticker"})
    base = base.merge(f, on=["date", "ticker"], how="left")
    # breadth of revisions: share of the last 4 weeks with EPS up
    return base.sort_values(["ticker", "date"]).reset_index(drop=True)
