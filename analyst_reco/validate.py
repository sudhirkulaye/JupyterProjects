"""Checks on an extracted row. Returns (status, [issues]).

status: OK        every check passed: written as is
        FLAG      soft issues: written only after a review (AI or person) clears or fixes them
        EXCEPTION required fields missing or values impossible: needs a review before anything is written
All three quarters in scope share Y0 = FY26, so a ticker's rows from different quarters and brokers are comparable.
"""
import statistics

from report import base_fy

REQUIRED = ["Price", "Target", "Reco", "EPS Y1", "EPS Y2", "Rev. Y1", "Rev. Y2"]
FIN_PROFILES = ("bank", "nbfc", "life", "general", "realestate", "finserv")  # EBIT column holds PAT


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def check_row(row, profile, notes=()):
    hard, soft = [], []
    for k in REQUIRED:
        if row.get(k) in (None, ""):
            hard.append(f"missing {k}")
    if profile not in FIN_PROFILES:
        for k in ("EBIT Y1", "EBIT Y2"):
            if row.get(k) is None:
                soft.append(f"missing {k}")
    else:
        if row.get("EBIT Y1") is None:
            soft.append("missing PAT (EBIT Y1)")
    price, tp = _f(row.get("Price")), _f(row.get("Target"))
    if price and tp:
        up = tp / price - 1
        if not -0.6 <= up <= 1.5:
            hard.append(f"target/price {tp:.0f}/{price:.0f} implausible")
        reco = (row.get("Reco") or "").lower()
        if reco in ("buy", "accumulate", "add") and up < -0.05:
            soft.append(f"{row['Reco']} with {up:.0%} upside")
        if reco in ("sell", "reduce") and up > 0.15:
            soft.append(f"{row['Reco']} with {up:.0%} upside")
    eps1 = _f(row.get("EPS Y1"))
    if price and eps1 and eps1 > 0:
        pe = price / eps1
        if not 2 <= pe <= 300:
            hard.append(f"P/E {pe:.1f} on EPS Y1 (EPS unit?)")
    mcap = _f(row.get("Mcap (Cr)"))
    rev1 = _f(row.get("Rev. Y1"))
    if mcap and rev1 and rev1 > 0:
        ps = mcap / rev1
        if not 0.02 <= ps <= 150:
            hard.append(f"Mcap/Rev {ps:.3g} (revenue unit?)")
    for a, b in (("Rev Y0", "Rev. Y1"), ("Rev. Y1", "Rev. Y2")):
        x, y = _f(row.get(a)), _f(row.get(b))
        if x and y and x > 0 and not 0.6 <= y / x <= 2.2:
            soft.append(f"{b}/{a} = {y / x:.2f}")
    for i in ("Y0", "Y1", "Y2"):
        m = _f(row.get(f"EBITDA% {i}"))
        if m is not None and not -1 <= m <= 1.2:
            soft.append(f"EBITDA% {i} = {m}")
        r = _f(row.get(f"ROCE% {i}"))
        if r is not None and not -1 <= r <= 2:
            soft.append(f"ROCE% {i} = {r}")
    if profile not in FIN_PROFILES:
        for i in ("Y1", "Y2"):
            e, rv = _f(row.get(f"EBIT {i}")), _f(row.get(f"Rev. {i}" if i != "Y0" else "Rev Y0"))
            if e is not None and rv and abs(e) > 1.05 * abs(rv):
                hard.append(f"EBIT {i} > revenue (unit?)")
    for n in notes:
        if "file time" in n:
            soft.append("report date not found (file date used)")
        if "-page report" in n:
            hard.append(n)
    status = "EXCEPTION" if hard else ("FLAG" if soft else "OK")
    return status, hard + soft


def cross_check(rows):
    """Compare rows of the same ticker across brokers and quarters; adds soft issues in place.

    rows: list of dicts with keys row, profile, status, issues, name.
    """
    by_ticker = {}
    for r in rows:
        by_ticker.setdefault(r["row"]["Ticker"], []).append(r)
    for tk, rs in by_ticker.items():
        for field, tol in (("Rev. Y1", 0.35), ("EPS Y1", 0.45), ("Rev. Y2", 0.40)):
            vals = [(r, _f(r["row"].get(field))) for r in rs]
            vals = [(r, v) for r, v in vals if v]
            brokers = {r["row"]["Broker"] for r, _ in vals}
            if len(brokers) < 3:
                continue
            for r, v in vals:
                others = [w for q, w in vals if q["row"]["Broker"] != r["row"]["Broker"]]
                med = statistics.median(others)
                if med and abs(v / med - 1) > tol and (v > 0) == (med > 0):
                    _add(r, f"{field} {v:,.1f} vs other brokers' median {med:,.1f}")
        # one broker's actuals for the same year must agree across its reports
        by_broker = {}
        for r in rs:
            q = str(r["row"].get("Quarter") or "")[:6]
            if q:
                by_broker.setdefault((r["row"]["Broker"], base_fy(q)), []).append(r)
        for (broker, fy), grp in by_broker.items():
            if len(grp) < 2:
                continue
            for field, tol in (("Rev Y0", 0.02), ("EBIT Y0", 0.03), ("EPS Y0", 0.03)):
                vals = [(r, _f(r["row"].get(field))) for r in grp]
                vals = [(r, v) for r, v in vals if v]
                if len(vals) < 2:
                    continue
                med = statistics.median(v for _, v in vals)
                for r, v in vals:
                    if med and abs(v / med - 1) > tol:
                        others = ", ".join(f"{w:,.1f}" for q, w in vals if q is not r)
                        _add(r, f"{field} (FY{fy % 100}) {v:,.1f} differs from {broker}'s other reports ({others})")
        shares = [(r, _f(r["row"].get("Mcap (Cr)")) / _f(r["row"].get("Price")))
                  for r in rs if _f(r["row"].get("Mcap (Cr)")) and _f(r["row"].get("Price"))]
        if len(shares) >= 3:
            med = statistics.median(s for _, s in shares)
            for r, s in shares:
                if abs(s / med - 1) > 0.2:
                    _add(r, f"Mcap/Price implies {s:,.2f} cr shares vs median {med:,.2f} (Mcap?)")


def _add(r, msg):
    r["issues"].append(msg)
    if r["status"] == "OK":
        r["status"] = "FLAG"
