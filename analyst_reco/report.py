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
            out.append(ReportFile(p, q, m.group(2).upper(), m.group(3).upper(), int(m.group(4) or 0), rel.parts[0]))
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
    found = M.collect(tbls)
    kind = M.year_kind(tbls)
    y0 = base_fy(rf.quarter)
    keys = {}
    for i in range(4):
        fy = y0 + i
        keys[f"Y{i}"] = [f"FY{fy % 100:02d}", f"CY{(fy - 1) % 100:02d}"] if kind == "FY" else [f"CY{(fy - 1) % 100:02d}", f"FY{fy % 100:02d}"]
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
