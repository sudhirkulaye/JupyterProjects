"""Row label -> metric, and the per-fiscal-year series of every metric in a report.

Amounts are converted to INR crore, percentages to fractions (24.6% -> 0.246), multiples and
per-share values are kept as written.
"""
import re
from dataclasses import dataclass

from tables import Table, USD_RE

AMOUNT = "amount"; PCT = "pct"; PER_SHARE = "per_share"; MULT = "multiple"

# metric -> (kind, [label regexes, matched against the lower-cased label]); earlier regex = better match
METRICS = {
    "revenue": (AMOUNT, [
        r"^(net |total |consolidated |adj\.? )?(sales|revenues?|revenue from operations?|income from operations?|"
        r"op(erating)?\.? (income|revenues?)|net op(erating)?\.? (income|revenues?)|net revenues? from op(eration)?s|"
        r"net sales|gross sales|total operating income|total income from operations?|rev\.? from op(eration)?s?)\b(?!.*( to |/|%|margin|mix|share|per ))",
        r"^(total income|net income)$",
    ]),
    "ebitda": (AMOUNT, [r"^(adj(usted)?\.? |reported |consolidated )?e ?b ?i ?t ?d ?a\b(?!.*(margin|%|gr|growth|/))"]),
    "dep": (AMOUNT, [r"^(add\.? )?(dep(reciation|n|\.)?|d ?& ?a|da|dda|d,d&a)\b(?!.*%)"]),
    "ebit": (AMOUNT, [r"^(adj(usted)?\.? |reported )?ebit\b(?!da)(?!.*(margin|%|gr|growth|incl))", r"^ebit \(incl"]),
    "pat": (AMOUNT, [
        r"^(pat|net profit|profit after tax|consol(idated)?\.? pat|reported pat|net income)\b(?!.*(margin|%|gr|growth|before|/|bps))",
        r"^(adj(usted)?\.? ?|core |normali[sz]ed |recurring )(pat|net (profit|income)|profit after tax|earnings)\b(?!.*(margin|%|gr|growth))",
    ]),
    "eps": (PER_SHARE, [
        r"^(adj(usted)?\.? |diluted |fully diluted |reported |basic )?eps\b(?!.*(gr|growth|chg|%|cagr))",
        r"^(core |normali[sz]ed )eps\b(?!.*(gr|growth|chg|%|cagr))",
    ]),
    "ebitda_margin": (PCT, [r"^(adj\.? )?ebitda (margin|%)", r"^ebitda margins?"]),
    "ebit_margin": (PCT, [r"^ebit (margin|%)"]),
    "roce": (PCT, [r"^(post[- ]tax |adj\.? |core )?ro ?ce\b(?!.*pre)", r"^return on (avg\.? |average )?capital employed",
                   r"^pre[- ]tax ro ?ce\b"]),
    "roe": (PCT, [r"^(adj\.? )?ro ?a?e\b", r"^return on (avg\.? |average )?equity"]),
    "roa": (PCT, [r"^ro ?a?a\b", r"^return on (avg\.? |average )?assets"]),
    "roev": (PCT, [r"^ro ?ev\b", r"^operating roev"]),
    "ev_ebitda": (MULT, [r"^ev ?/ ?(adj\.? )?ebitda"]),
    "ev_ebit": (MULT, [r"^ev ?/ ?ebit\b(?!da)"]),
    "nd_ebitda": (MULT, [r"^net debt ?/ ?(adj\.? )?ebitda"]),
    "pe": (MULT, [r"^(p ?/ ?e|pe|per|p/e ratio)\b(?!.*(band|avg|relative))"]),
    "pb": (MULT, [r"^(adj(usted)?\.? )?(p ?/ ?bv?|price ?/ ?book|p ?/ ?bv)\b"]),
    "pabv": (MULT, [r"^p ?/ ?abv\b"]),
    "pev": (MULT, [r"^p ?/ ?ev\b", r"^price ?/ ?ev\b", r"^p/ievps"]),
    "bvps": (PER_SHARE, [r"^(bv|bvps|book value)( ?/ ?sh(are)?)?\b(?!.*%)"]),
    "abvps": (PER_SHARE, [r"^(abv|abvps|adj(usted)?\.? book value)( ?/ ?sh(are)?)?\b"]),
    # financials
    "nii": (AMOUNT, [r"^(net interest income|nii)\b(?!.*(margin|%|gr|growth|/))"]),
    "ppop": (AMOUNT, [r"^(ppop|pre[- ]provision (operating )?profits?|operating profits?)\b(?!.*(margin|%|gr|growth|/))"]),
    "nim": (PCT, [r"^(nim|nims|net interest margin)s?\b(?!.*(gr|growth))"]),
    "loans": (AMOUNT, [r"^(gross |net )?(loans|advances|loan book|loan assets)( \(.*\))?$", r"^(net |gross )?advances\b(?!.*(gr|growth|%))"]),
    "aum": (AMOUNT, [r"^(total |closing |average |avg\.? |qaa|qa|a)?aum\b(?!.*(gr|growth|%|yield|/))", r"^assets under management"]),
    "credit_cost": (PCT, [r"^(calc\.? )?credit costs?\b"]),
    "gnpa": (PCT, [r"^(gnpa|gross npa|gross stage ?3|gs3|gross npl)s?\b"]),
    "nnpa": (PCT, [r"^(nnpa|net npa|net stage ?3|ns3|net npl)s?\b"]),
    # insurance
    "premium": (AMOUNT, [r"^(gross written premiums?|gwp|gdpi|gross premiums?( written| income)?|gross direct premium( income)?|"
                          r"total gross premium)\b(?!.*(gr|growth|%))",
                          r"^(total premiums?|premium income)\b(?!.*(gr|growth|%))",
                          r"^(net premiums?( earned| written| income)?|nep|net earned premiums?)\b(?!.*(gr|growth|%))"]),
    "ape": (AMOUNT, [r"^(ape|annuali[sz]ed premium equivalent)\b(?!.*(gr|growth|%))"]),
    "vnb": (AMOUNT, [r"^(vnb|value of new business)\b(?!.*(margin|%|gr|growth))"]),
    "vnb_margin": (PCT, [r"^(vnb margin|vnb %|new business margin)"]),
    "ev": (AMOUNT, [r"^(embedded value|ev|iev)\b(?!.*(/|gr|growth|%|ebitda|sales))"]),
    "combined_ratio": (PCT, [r"^(combined ratio)"]),
}
MARGIN_FOLLOWERS = {"ebitda": "ebitda_margin", "ebit": "ebit_margin"}
MARGIN_ROW = re.compile(r"^(margins?|% of (net )?(sales|revenues?|total revenues?)|as a percentage of net sales|"
                        r"(margin|margins) ?\(%\)|% margin|margin %)\b", re.I)
_COMPILED = {m: (k, [re.compile(r, re.I) for r in rs]) for m, (k, rs) in METRICS.items()}
STATEMENT_RE = re.compile(r"income statement|profit\s*(&|and)\s*loss|\bp\s*&\s*l\b|key financials|financials?\s*(&|and)\s*valuations?|"
                          r"financial summary|financial snapshot|financials\s*-?\s*(consolidated|standalone)|ambit estimates|"
                          r"key financial", re.I)
BALANCE_RE = re.compile(r"balance sheet", re.I)
FLOW_METRICS = {"revenue", "ebitda", "dep", "ebit", "pat", "nii", "ppop"}
GROWTH_RE = re.compile(r"(yoy|growth|gr\.|% ?chg|change|cagr|\bchg\b|\bgr\b)", re.I)


def classify(label: str):
    """(metric, rank) for a row label, or (None, None)."""
    lab = re.sub(r"\s+", " ", label.strip().lower().replace("’", "'"))
    lab = re.sub(r"^[-•▪◼\*]+\s*", "", lab)
    if USD_RE.search(label) or GROWTH_RE.search(lab.split("(")[0]):
        return None, None
    for metric, (_, rxs) in _COMPILED.items():
        for rank, rx in enumerate(rxs):
            if rx.search(lab):
                return metric, rank
    return None, None


@dataclass
class Cell:
    value: float
    table: Table
    label: str
    rank: int


def _convert(kind, v, pct, unit):
    if v is None:
        return None
    if kind == AMOUNT:
        return None if unit is None else v * unit
    if kind == PCT:
        # 24.6 or 24.6% -> 0.246; a ratio already below 1 written without % (0.246) is rare in these reports
        return v / 100.0
    return v


def collect(tables: list[Table], default_unit=None):
    """metric -> fiscal label ('FY27') -> list[Cell], best first.

    Tables with more year columns (full statements) rank before the front-page snapshot.
    """
    found = {}
    order = sorted(range(len(tables)), key=lambda i: (0 if STATEMENT_RE.search(tables[i].context) else 1,
                                                      -min(tables[i].ncols, 5), tables[i].page, tables[i].line))
    for ti in order:
        t = tables[ti]
        balance_sheet = bool(BALANCE_RE.search(t.context))
        prev = None
        for row in t.rows:
            metric, rank = classify(row.label)
            if balance_sheet and metric in FLOW_METRICS:
                continue                                   # accumulated depreciation etc.
            if metric is None and prev in MARGIN_FOLLOWERS and MARGIN_ROW.search(row.label.strip()):
                metric, rank = MARGIN_FOLLOWERS[prev], 5
            if metric is None:
                if not row.label.lower().startswith(("yoy", "growth", "% chg", "gr.")):
                    prev = None
                continue
            prev = metric
            kind = METRICS[metric][0]
            if kind == PCT and (row.unit is not None or re.search(r"\((rs|inr|₹)", row.label, re.I)
                                or any(v is not None and abs(v) > 150 for v in row.values)
                                or (metric in ("gnpa", "nnpa", "credit_cost")
                                    and any(v is not None and abs(v) > 25 for v in row.values))):
                prev = None
                continue                                   # an amount row (GNPA in Rs bn), not a ratio
            if metric in ("roce", "roe", "roev") and all(v is None or abs(v) < 1 for v in row.values):
                continue                                   # a returns row printed as 0.1, 0.1, ... (lost digits)
            if kind == MULT and any(v is not None and abs(v) > 500 for v in row.values):
                continue                                   # EV/EBITDA printed in units, not a multiple
            unit = row.unit or t.unit or default_unit
            for y, v in zip(t.years, row.values):
                cv = _convert(kind, v, row.pct, unit)
                if cv is None:
                    continue
                if metric in ("loans", "aum") and abs(cv) < 50:
                    continue                               # a growth or ratio row, not a book size
                key = f"{'CY' if y.cal else 'FY'}{y.fy % 100:02d}"
                found.setdefault(metric, {}).setdefault(key, []).append(Cell(cv, t, row.label, rank))
    for m in found:
        for k in found[m]:
            found[m][k].sort(key=lambda c: c.rank)          # stable: table order kept within a rank
    return found


def year_kind(tables):
    """'CY' when the statement tables are calendar-year, else 'FY'."""
    cy = sum(1 for t in tables for y in t.years if y.cal)
    fy = sum(1 for t in tables for y in t.years if not y.cal)
    return "CY" if cy > fy else "FY"
