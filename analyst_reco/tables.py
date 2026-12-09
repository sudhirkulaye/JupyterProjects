"""Generic parser for the financial tables in broker report text.

pypdfium2 gives one text line per table row, e.g.
    Year to March (Rs bn) FY25 FY26 FY27E FY28E FY29E
    Revenue 2,553 2,670 2,943 3,046 3,140
A header line ends in two or more consecutive fiscal-year tokens; the lines under it whose
trailing numbers match the number of year columns are its rows. Units come from the header,
the lines just above it, or the row label.
"""
import re
from dataclasses import dataclass, field

YEAR_RE = re.compile(
    r"^(?:(?P<p>FY|CY)(?P<y>\d{2}|20\d{2})|(?P<y4>20[1-4]\d)|(?P<m>Mar|Dec|Jun|Sep)[-']?(?P<my>\d{2}))"
    r"(?P<e>[EAFPB])?\*{0,2}$", re.I)
NUM_RE = re.compile(r"^\(?[-+]?(?:\d{1,3}(?:,\d{2,3})+|\d+)?(?:\.\d+)?\)?%?x?$", re.I)
NULL_TOKENS = {"-", "--", "–", "—", "na", "n.a.", "n.a", "nm", "n.m.", "nmf", "nil", "neg", "na%"}

UNIT_PATTERNS = [   # (regex, multiplier to INR crore)
    (re.compile(r"(?:INR|Rs\.?|₹)\s*(?:'?\s*)?(?:cr|crore|crores)\b|\((?:cr|crore)\)|\bin\s+(?:Rs\.?\s*)?crores?\b", re.I), 1.0),
    (re.compile(r"(?:INR|Rs\.?|₹)\s*(?:tn|trillion|trn)\b", re.I), 100000.0),
    (re.compile(r"(?:INR|Rs\.?|₹)\s*(?:b|bn|billion|bln)\b", re.I), 100.0),
    (re.compile(r"(?:INR|Rs\.?|₹)\s*(?:m|mn|million|mln)\b", re.I), 0.1),
    (re.compile(r"(?:INR|Rs\.?|₹)\s*(?:lakh|lakhs|lac)\b", re.I), 0.01),
]
USD_RE = re.compile(r"US\$|USD|\$\s*(?:m|mn|bn)", re.I)


def unit_of(text: str):
    """Multiplier to INR crore named in text, or None."""
    for rx, mult in UNIT_PATTERNS:
        if rx.search(text):
            return mult
    return None


@dataclass
class Year:
    fy: int          # 4-digit year the fiscal year ends in (FY27 -> 2027; CY26 -> 2026)
    cal: bool        # calendar-year column (CY26, Dec-26)
    est: bool        # marked E / F / P

    @property
    def label(self):
        return f"{'CY' if self.cal else 'FY'}{self.fy % 100:02d}{'E' if self.est else ''}"


def parse_year(tok: str):
    m = YEAR_RE.match(tok.strip())
    if not m:
        return None
    if m.group("y"):
        y = int(m.group("y")); y = y + 2000 if y < 100 else y
        cal = m.group("p").upper() == "CY"
    elif m.group("y4"):
        y = int(m.group("y4")); cal = False
    else:
        y = 2000 + int(m.group("my")); cal = m.group("m").lower() == "dec"
    if not 2010 <= y <= 2045:
        return None
    e = (m.group("e") or "").upper()
    return Year(y, cal, e in ("E", "F", "P", "B"))


def parse_num(tok: str):
    """(value, is_percent) or None for a numeric cell; ('null', False) for -, NA, NM."""
    t = tok.strip().replace("−", "-")
    if t.lower() in NULL_TOKENS:
        return ("null", False)
    if not NUM_RE.match(t) or not re.search(r"\d", t):
        return None
    pct = t.endswith("%")
    neg = t.startswith("(") and t.endswith(")") or t.startswith("(") and t.endswith(")%")
    t = t.strip("()%xX").replace(",", "")
    if t.endswith(")"):
        t = t[:-1]
    try:
        v = float(t)
    except ValueError:
        return None
    return (-v if neg else v, pct)


@dataclass
class Row:
    label: str
    values: list          # float or None per year column
    pct: bool             # values were written with %
    unit: float | None    # multiplier named in the row label


@dataclass
class Table:
    page: int             # 0-based
    line: int
    years: list
    unit: float | None
    context: str          # header line + up to 3 lines above (title)
    rows: list = field(default_factory=list)

    @property
    def ncols(self):
        return len(self.years)


def split_header(line: str):
    """(label, [Year]) when the line ends in >= 2 consecutive increasing fiscal-year tokens."""
    toks = line.split()
    ys = []
    i = len(toks)
    while i > 0:
        y = parse_year(toks[i - 1])
        if y is None:
            break
        ys.insert(0, y); i -= 1
    if len(ys) < 2:
        return None
    fys = [y.fy for y in ys]
    if any(b - a != 1 for a, b in zip(fys, fys[1:])):
        return None           # repeated groups (new / old / change) or quarterly: not a statement table
    label = " ".join(toks[:i])
    return label, ys


def split_row(line: str, ncols: int):
    toks = line.split()
    vals = []
    i = len(toks)
    while i > 0 and len(vals) < ncols + 4:
        p = parse_num(toks[i - 1])
        if p is None:
            break
        vals.insert(0, p); i -= 1
    if len(vals) != ncols or i == 0:
        return None
    label = " ".join(toks[:i]).strip(" :")
    if not re.search(r"[A-Za-z]", label):
        return None
    values = [None if v == "null" else v for v, _ in vals]
    pct = any(p for _, p in vals)
    return label, values, pct


def parse_tables(pages: list[str]) -> list[Table]:
    out = []
    for pi, text in enumerate(pages):
        lines = [l.strip() for l in text.split("\n")]
        cur = None
        blank_run = 0
        for li, line in enumerate(lines):
            if not line:
                continue
            h = split_header(line)
            if h:
                label, ys = h
                ctx = " | ".join(lines[max(0, li - 3): li + 1])
                unit = unit_of(line)
                for k in range(li - 1, max(-1, li - 4), -1):      # nearest title line above that names a unit
                    if unit is not None:
                        break
                    if not re.search(r"avg\.?\s*val|daily|value traded|mdv", lines[k], re.I):
                        unit = unit_of(lines[k])
                cur = Table(pi, li, ys, unit, ctx)
                out.append(cur)
                blank_run = 0
                continue
            if cur is None:
                continue
            if line.lower().startswith("source"):
                cur = None
                continue
            r = split_row(line, cur.ncols)
            if r:
                label, values, pct = r
                cur.rows.append(Row(label, values, pct, unit_of(label)))
                blank_run = 0
            else:
                blank_run += 1
                if blank_run > 12:     # long prose: the table has ended
                    cur = None
    return [t for t in out if t.rows]
