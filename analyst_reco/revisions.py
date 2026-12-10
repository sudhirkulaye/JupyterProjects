"""Revision column (header 'Reco | TP | Revenue | Margin | EPS'): each row against the same broker's previous report on the stock.

Format, e.g.  "Reco Hold>Buy | TP +12% | FY27 Rev +1% Mgn +20bp EPS -3% | FY28 Rev +3% Mgn +40bp EPS -8%"
  Reco   =          same rating;  Hold>Buy / Buy>Hold  rating changed (direction from the order below)
  TP     +12%       change in target price
  FYxx              one block per forward year (Y1, Y2, Y3) that both reports have, matched by fiscal year
  Rev/EPS +3%       % change of the estimate; 'neg>pos' / 'pos>neg' when the sign flips
  Mgn +40bp         change in EBITDA margin, basis points
  Split x0.2        stock split/bonus between the reports: previous TP and EPS scaled before comparing
  Rev ? / Mgn ? / EPS ? / TP ?   move too big to be a revision (basis or unit differs between the two reports)
An item is left out when either report lacks the figure. Blank for FY26Q1 rows and for a broker's first report on a stock.
"""
import math
import re

HEADER_PREFIX = "Reco |"
RANK = {"Sell": 0, "Reduce": 1, "Underperform": 1, "Hold": 2, "Neutral": 2, "Add": 3, "Accumulate": 3,
        "Buy": 4, "Outperform": 4}
SERIES = {"Rev": ["Rev Y0", "Rev. Y1", "Rev. Y2", "Rev. Y3"],
          "Mgn": ["EBITDA% Y0", "EBITDA% Y1", "EBITDA% Y2", "EBITDA% Y3"],
          "EPS": ["EPS Y0", "EPS Y1", "EPS Y2", "EPS Y3"]}


def base_fy(quarter):
    q = str(quarter or "")[:6]
    if not re.fullmatch(r"FY\d\dQ[1-4]", q):
        return None
    fy = 2000 + int(q[2:4])
    return fy if q[-1] == "4" else fy - 1


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _pct(new, old):
    if new is None or old is None:
        return None
    if old == 0:
        return None
    if (old < 0) != (new < 0) and new != 0:
        return "neg>pos" if new > 0 else "pos>neg"
    p = (new - old) / abs(old) * 100
    return f"{p:+.0f}%" if round(p) != 0 else "0%"


CLEAN = (1 / 10, 1 / 5, 1 / 4, 1 / 3, 1 / 2, 2, 3, 4, 5, 10)


def split_factor(cur, prev):
    """Clean split/bonus factor when price and TP both moved by about the same clean ratio, else 1."""
    p, q, t, u = (_num(cur.get("Price")), _num(prev.get("Price")), _num(cur.get("Target")), _num(prev.get("Target")))
    if not all(x and x > 0 for x in (p, q, t, u)):
        return 1
    rp, rt = p / q, t / u
    if 0.6 < rp < 1.7:
        return 1
    k = min(CLEAN, key=lambda c: abs(math.log(rt / c)))
    if abs(math.log(rt / k)) >= math.log(1.35) or abs(math.log(rp / k)) >= math.log(1.6):
        return 1
    bc, bp = base_fy(cur.get("Quarter")), base_fy(prev.get("Quarter"))
    if bc and bp:                                  # EPS must have moved by the same factor
        for i in range(4):
            j = bc + i - bp
            if 0 <= j <= 3:
                n, o = _num(cur.get(SERIES["EPS"][i])), _num(prev.get(SERIES["EPS"][j]))
                if n and o and n * o > 0:
                    return k if abs(math.log(n / o / k)) < math.log(1.5) else 1
    return k


def _odd(name, n, o):
    """True when a change is too big to be a revision (basis or unit mismatch between the reports)."""
    if name == "Mgn":
        return abs(n - o) >= 0.15
    if not o or (n < 0) != (o < 0) or n == 0:
        return False
    r = n / o
    if name == "Rev":
        return r >= 2 or r <= 0.5
    if name == "TP":
        return r >= 1.8 or r <= 0.55
    return min(abs(n), abs(o)) >= 2 and (r >= 4 or r <= 0.25)


def describe(cur, prev):
    """cur, prev: dicts header -> value. Returns the indicator text, or None."""
    parts = []
    k_split = split_factor(cur, prev)
    a, b = prev.get("Reco"), cur.get("Reco")
    if a and b:
        parts.append("Reco =" if a == b else f"Reco {a}>{b}")
    if k_split != 1:
        parts.append(f"Split x{k_split:g}" if k_split >= 1 else f"Split x{k_split:.2g}")
    n, o = _num(cur.get("Target")), _num(prev.get("Target"))
    o = o * k_split if o is not None else None
    if n is not None and o is not None:
        t = "?" if _odd("TP", n, o) else _pct(n, o)
        if t:
            parts.append(f"TP {t}")
    bc, bp = base_fy(cur.get("Quarter")), base_fy(prev.get("Quarter"))
    if bc and bp:
        for k in (1, 2, 3):                       # every forward year of this row
            j = bc + k - bp                       # same fiscal year in the previous report
            if not 0 <= j <= 3:
                continue
            items = []
            for name, cols in SERIES.items():
                n, o = _num(cur.get(cols[k])), _num(prev.get(cols[j]))
                if n is None or o is None:
                    continue
                if name == "EPS":
                    o = o * k_split
                if name == "Mgn" and (abs(n) > 1.5 or abs(o) > 1.5):  # not a fraction: skip
                    continue
                if _odd(name, n, o):
                    items.append(f"{name} ?")
                elif name == "Mgn":
                    items.append(f"Mgn {(n - o) * 10000:+.0f}bp")
                else:
                    p = _pct(n, o)
                    if p:
                        items.append(f"{name} {p}")
            if items:
                parts.append(f"FY{(bc + k) % 100:02d} " + " ".join(items))
    return " | ".join(parts) or None


def fill(ws):
    """Recompute the revision column for every data row of the AnalystsReco sheet (rows must be in date order)."""
    header = [c.value for c in ws[1]]
    rc = next((i for i, h in enumerate(header) if isinstance(h, str) and h.startswith(HEADER_PREFIX)), None)
    if rc is None:
        return 0
    col = {h: i for i, h in enumerate(header) if h}
    last, n = {}, 0
    for row in ws.iter_rows(min_row=2):
        v = {h: row[i].value for h, i in col.items()}
        if not v.get("Ticker"):
            continue
        key = (str(v["Ticker"]).strip().upper(), str(v.get("Broker") or "").strip().upper())
        prev = last.get(key)
        text = None
        if prev is not None and not str(v.get("Quarter") or "").startswith("FY26Q1"):
            text = describe(v, prev)
        if row[rc].value != text:
            row[rc].value = text
            n += 1
        last[key] = v
    return n
