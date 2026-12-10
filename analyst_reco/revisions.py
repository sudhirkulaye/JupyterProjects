"""Revision column (header 'Reco | TP | Revenue | Margin | EPS'): each row against the same broker's previous report on the stock.

Format, e.g.  "Reco Hold>Buy | TP +12% | FY28 Rev +3% Mgn +40bp EPS -8%"
  Reco   =          same rating;  Hold>Buy / Buy>Hold  rating changed (direction from the order below)
  TP     +12%       change in target price
  FYxx              the fiscal year compared: the row's Y2 year if the previous report has it, else Y1
  Rev/EPS +3%       % change of the estimate; 'neg>pos' / 'pos>neg' when the sign flips
  Mgn +40bp         change in EBITDA margin, basis points
An item is left out when either report lacks the figure. Blank for FY26Q1 rows and for a broker's first report on a stock.
"""
import re
from datetime import datetime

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


def describe(cur, prev):
    """cur, prev: dicts header -> value. Returns the indicator text, or None."""
    parts = []
    a, b = prev.get("Reco"), cur.get("Reco")
    if a and b:
        parts.append("Reco =" if a == b else f"Reco {a}>{b}")
    t = _pct(_num(cur.get("Target")), _num(prev.get("Target")))
    if t:
        parts.append(f"TP {t}")
    bc, bp = base_fy(cur.get("Quarter")), base_fy(prev.get("Quarter"))
    if bc and bp:
        for k in (2, 1):
            j = bc + k - bp                       # same fiscal year in the previous report
            if not 0 <= j <= 3:
                continue
            items = []
            for name, cols in SERIES.items():
                n, o = _num(cur.get(cols[k])), _num(prev.get(cols[j]))
                if n is None or o is None:
                    continue
                if name == "Mgn":
                    if abs(n) > 1.5 or abs(o) > 1.5:  # not a fraction: skip
                        continue
                    items.append(f"Mgn {(n - o) * 10000:+.0f}bp")
                else:
                    p = _pct(n, o)
                    if p:
                        items.append(f"{name} {p}")
            if items:
                parts.append(f"FY{(bc + k) % 100:02d} " + " ".join(items))
                break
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
