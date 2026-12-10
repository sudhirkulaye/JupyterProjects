"""Inventory of report PDFs and extraction of one report into a record."""
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import fields
import metrics as M
import tables
from config import BROKERS, QUARTERS, REPORTS_DIR
from pdftext import pages as pdf_pages

FILE_RE = re.compile(r"^(FY\d{2}Q[1-4])_(.+)_(AMBIT|MOSL|PL|AXIS)(?:_(\d+))?\.pdf$", re.I)


@dataclass
class ReportFile:
    path: Path
    quarter: str          # FY27Q2
    ticker: str
    broker: str
    seq: int              # 0 = result update, n = n-th company update after it
    sector: str           # industry folder, e.g. FinancialServices-BanksLargePrivate

    @property
    def quarter_label(self):
        """Quarter value written in the sheet: FY27Q2, or FY27Q2_CU for a company update."""
        return self.quarter + ("_CU" if self.seq else "")

    @property
    def name(self):
        return self.path.name


def scan(quarters=QUARTERS, skip_folders=("Temp",)):
    out, skipped = [], []
    for q in quarters:
        for p in sorted((REPORTS_DIR / q).rglob("*.pdf")):
            rel = p.relative_to(REPORTS_DIR / q)
            if len(rel.parts) != 2 or rel.parts[0] in skip_folders:
                skipped.append(p); continue
            m = FILE_RE.match(p.name)
            if not m or m.group(1).upper() != q or m.group(3).upper() not in BROKERS:
                skipped.append(p); continue
            out.append(ReportFile(p, q, m.group(2).strip().upper(), m.group(3).strip().upper(), int(m.group(4) or 0), rel.parts[0]))
    return out, skipped


def profile(sector: str) -> str:
    s = sector.lower()
    if "insurancelife" in s:
        return "life"
    if "insurancegeneral" in s:
        return "general"
    if "bank" in s or "smallfinancebank" in s:
        return "bank"
    if any(k in s for k in ("nbfc", "mfimicrofinance", "infrastructurefinance", "housingfinance")):
        return "nbfc"
    if "realestate" in s:
        return "realestate"
    if any(k in s for k in ("-amc", "capitalmarkets", "wealthmgmt", "stockbroking", "fintech")):
        return "finserv"
    return "corporate"


def base_fy(quarter: str) -> int:
    """Fiscal year (4-digit) of Y0, the last reported full year, for a quarter folder."""
    fy = 2000 + int(quarter[2:4]); qn = int(quarter[-1])
    return fy if qn == 4 else fy - 1


@dataclass
class Record:
    rf: ReportFile
    profile: str
    ok_text: bool
    front: dict = field(default_factory=dict)
    years: dict = field(default_factory=dict)       # metric -> {"Y0": v, ..., "Y3": v}
    year_labels: list = field(default_factory=list)  # ["FY26", "FY27E", ...] as found
    src: dict = field(default_factory=dict)         # metric -> "p7 'Revenue'"
    notes: list = field(default_factory=list)


def _pick(found, metric, key):
    """Best cell for a metric and year: the value most tables agree on (within 2%), ties to the best-ranked.

    A table with a wrong unit label (an assumptions table saying 'Rs bn' over Rs mn values) is outvoted
    by the statement tables.
    """
    cells = found.get(metric, {}).get(key)
    if not cells:
        return None
    top = min(c.rank for c in cells)
    cells = [c for c in cells if c.rank == top]           # vote only among the best label match
    if len(cells) == 1:
        return cells[0]
    best, best_n = None, 0
    for i, c in enumerate(cells):
        n = sum(1 for d in cells if abs(d.value - c.value) <= 0.02 * max(abs(c.value), 1e-9))
        if n > best_n:
            best, best_n = c, n
    return best


def extract(rf: ReportFile) -> Record:
    pgs = pdf_pages(rf.path)
    rec = Record(rf, profile(rf.sector), bool(pgs) and sum(len(p) for p in pgs) > 500)
    if len(pgs) > 60:
        rec.notes.append(f"{len(pgs)}-page report (sector/thematic?): values may belong to another company")
    if not rec.ok_text:
        rec.notes.append("no text layer")
        return rec
    rec.front = fields.front_page(rf.broker, pgs, window=date_window(rf.quarter))
    if rec.front.get("date") is None:
        rec.front["date"] = load_date_fallback(rf)
        rec.notes.append("date from file time")
    tbls = tables.parse_tables(pgs)
    infer_units(tbls, rec)
    tbls = anchor_tables(tbls, rec)
    found = M.collect(tbls)
    kind = M.year_kind(tbls)
    y0 = base_fy(rf.quarter)
    keys = {}
    # Q3 reports (Jan-Feb) come after the calendar year closes: CY Y0 is the year just ended, one later than the FY rule gives
    cy_shift = 1 if rf.quarter.endswith("Q3") and kind != "FY" else 0
    for i in range(4):
        fy = y0 + i
        keys[f"Y{i}"] = [f"FY{fy % 100:02d}", f"CY{(fy - 1) % 100:02d}"] if kind == "FY" else [f"CY{(fy - 1 + cy_shift) % 100:02d}", f"FY{(fy + cy_shift) % 100:02d}"]
    rec.year_labels = sorted({y.label for t in tbls for y in t.years})
    for metric in found:
        series = {}
        for yk, cands in keys.items():
            for k in cands:
                c = _pick(found, metric, k)
                if c:
                    series[yk] = c.value
                    if yk == "Y1":
                        rec.src[metric] = f"p{c.table.page + 1} '{c.label}'"
                    break
        if series:
            rec.years[metric] = series
    # EPS not printed (one-page notes, some snapshots): PAT / shares, shares = market cap / price
    f = rec.front
    pat = rec.years.get("pat")
    if "eps" not in rec.years and pat and f.get("mcap_cr") and f.get("price"):
        shares_cr = f["mcap_cr"] / f["price"]
        rec.years["eps"] = {y: round(v / shares_cr, 1) for y, v in pat.items() if v is not None}
        rec.notes.append("EPS derived as PAT / (market cap / price)")
    return rec


UNITS = (1.0, 100.0, 0.1, 0.01, 100000.0, 1000.0)


def _snap(ratio):
    for u in UNITS:
        if abs(ratio / u - 1) < 0.04:
            return u
    return None


def infer_units(tbls, rec):
    """Give a unit to statement tables that print none (MOSL detail pages are often INR m with no label).

    1) the same metric and year in a table whose unit is known: the ratio of the two values is the unit;
    2) else PAT x unit = EPS x shares (shares = market cap / price).
    """
    known = M.collect(tbls)
    amount_metrics = {m for m, (k, _) in M.METRICS.items() if k == M.AMOUNT}
    for t in tbls:
        if t.unit is not None:
            continue
        votes = {}
        for row in t.rows:
            metric, _ = M.classify(row.label)
            if metric not in amount_metrics or row.unit is not None:
                continue
            for y, v in zip(t.years, row.values):
                key = f"{'CY' if y.cal else 'FY'}{y.fy % 100:02d}"
                cells = known.get(metric, {}).get(key)
                if not v or not cells:
                    continue
                u = _snap(cells[0].value / v)
                if u:
                    votes[u] = votes.get(u, 0) + 1
        if votes:
            t.unit = max(votes, key=votes.get)
            continue
        f = rec.front
        if not f.get("mcap_cr") or not f.get("price"):
            continue
        shares_cr = f["mcap_cr"] / f["price"]
        eps = known.get("eps", {})
        for row in t.rows:
            metric, _ = M.classify(row.label)
            if metric != "pat":
                continue
            for y, v in zip(t.years, row.values):
                key = f"{'CY' if y.cal else 'FY'}{y.fy % 100:02d}"
                if v and key in eps and eps[key][0].value:
                    u = _snap(eps[key][0].value * shares_cr / v)
                    if u:
                        votes[u] = votes.get(u, 0) + 1
        if votes:
            t.unit = max(votes, key=votes.get)
            rec.notes.append(f"p{t.page + 1}: unit x{t.unit} inferred from EPS x shares")
    # 3) a continuation table (balance sheet under an income statement) takes the unit of the table before it
    for prev, t in zip(tbls, tbls[1:]):
        if t.unit is None and prev.unit is not None and 0 <= t.page - prev.page <= 1 and t.ncols == prev.ncols:
            t.unit = prev.unit


TOPLINE = ("revenue", "nii", "premium")


def _topline(t):
    """{year key: value in crore} of a table's first top-line row (revenue / NII / premium), and the metric."""
    for row in t.rows:
        metric, rank = M.classify(row.label)
        if metric in TOPLINE and rank <= 1 and not row.pct and row.unit is None:
            unit = t.unit
            if unit is None:
                return metric, None
            out = {}
            for y, v in zip(t.years, row.values):
                if v:
                    out[f"{'CY' if y.cal else 'FY'}{y.fy % 100:02d}"] = v * unit
            return metric, out
    return None, None


def _rescale(t, f):
    t.unit = t.unit * f
    for row in t.rows:
        if row.unit is not None:
            row.unit = row.unit * f


def _shift(key, n):
    return f"{key[:2]}{(int(key[2:]) + n) % 100:02d}"


def anchor_tables(tbls, rec):
    """Keep tables consistent with the front-page snapshot (the company's headline numbers).

    A table whose top line is ~1000x the snapshot's had its unit printed wrong (INR b over INR m): rescale it.
    A table whose top line differs otherwise (segment, subsidiary, peer table) is dropped.
    """
    anchor = next((t for t in tbls if t.page <= 1 and _topline(t)[1]), None)
    if anchor is None:
        return tbls
    am, av = _topline(anchor)
    mcap = rec.front.get("mcap_cr")
    sane = lambda d: not mcap or all(0.005 <= mcap / abs(v) <= 300 for v in d.values() if v)
    if not sane(av):
        others = [_topline(t) for t in tbls if t is not anchor]
        others = [v for m, v in others if m == am and v]

        def confirmed(f):        # another table agrees with the rescaled snapshot
            return any(sum(1 for k in v if k in av and av[k] and 0.98 <= v[k] / (av[k] * f) <= 1.02) >= 2 for v in others)
        for f in (1000, 0.001):
            if sane({k: v * f for k, v in av.items()}) and confirmed(f):
                _rescale(anchor, f)
                rec.notes.append(f"p{anchor.page + 1}: snapshot unit corrected (x{f}) to fit the market cap")
                am, av = _topline(anchor)
                break
        else:
            return tbls

    def _ratio(vals, shift=0):
        rs = sorted(vals[k] / av[_shift(k, shift)] for k in vals
                    if _shift(k, shift) in av and av[_shift(k, shift)] and vals[k])
        return rs[len(rs) // 2] if rs else None

    keep, dropped_pages, rescaled = [], set(), []
    for t in tbls:
        if t is anchor:
            keep.append(t); continue
        m, vals = _topline(t)
        if m != am or not vals:
            keep.append(t); continue
        r = _ratio(vals)
        if r is None:            # no common year: compare the table's last year with the snapshot's first
            last, first = vals[max(vals)], av[min(av)]
            if first and last and not 0.33 <= last / first <= 3:
                rec.notes.append(f"p{t.page + 1}: table dropped, {am} far from the front-page snapshot (segment?)")
                dropped_pages.add(t.page)
            else:
                keep.append(t)
            continue
        if not 0.95 <= r <= 1.05 and any(x and 0.98 <= x <= 1.02 for x in (_ratio(vals, -1), _ratio(vals, 1))):
            rec.notes.append(f"p{anchor.page + 1}: snapshot years look shifted; tables kept as they are")
            return tbls
        if 0.95 <= r <= 1.05:
            keep.append(t)
        elif abs(r / 1000 - 1) < 0.03 or abs(r * 1000 - 1) < 0.03:
            rescaled.append((t.page, t.unit, 0.001 if r > 1 else 1000))
            _rescale(t, 0.001 if r > 1 else 1000)
            rec.notes.append(f"p{t.page + 1}: unit corrected to match the front-page snapshot")
            keep.append(t)
        else:
            rec.notes.append(f"p{t.page + 1}: table dropped, {am} {r:.2f}x the front-page snapshot (segment?)")
            dropped_pages.add(t.page)
    # the rest of a mislabelled statement block (ratios, balance sheet, cash flow) carries the same wrong unit
    for page, unit, f in rescaled:
        for t in keep:
            if not _topline(t)[0] and page <= t.page <= page + 2 and t.unit == unit:
                _rescale(t, f)
    # ratio / cash-flow tables of a dropped segment sit on its page or the next one
    return [t for t in keep if t is anchor or _topline(t)[0] or not
            (t.page in dropped_pages or (t.page - 1) in dropped_pages)]


def load_date_fallback(rf: ReportFile):
    d = datetime.fromtimestamp(rf.path.stat().st_mtime)
    return datetime(d.year, d.month, d.day)


def date_window(quarter: str):
    """Dates a report on this quarter can carry: from the quarter's last month to 7 months after it."""
    fy = 2000 + int(quarter[2:4]); qn = int(quarter[-1])
    end_month = {1: 6, 2: 9, 3: 12, 4: 3}[qn]
    end_year = fy - 1 if qn in (1, 2, 3) else fy
    start = datetime(end_year, end_month, 1)
    m = end_month + 7; y = end_year + (m - 1) // 12; m = (m - 1) % 12 + 1
    return start, datetime(y, m, 28)
