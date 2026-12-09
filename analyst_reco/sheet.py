"""Read the AnalystsReco sheet (values + yellow 'verified' flag).

Values are Excel's cached results. A workbook last saved by openpyxl has no cached results, so the simple
formulas the sheet uses are worked out here: arithmetic ('=1440.3-142.4') and ratios of two cells of the
row ('=IF(AND(O5<>"",K5<>""),O5/K5,"")'). Growth formulas are left empty.
"""
import re
from dataclasses import dataclass

import openpyxl
from openpyxl.utils import column_index_from_string

from config import RECO_SHEET, TRACKER_XLSX

VERIFIED = "FFFFFF00"
ARITH = re.compile(r"^=\s*[-+]?[\d.\s+\-*/()]+$")
RATIO = re.compile(r'^=IF\(AND\(([A-Z]{1,3})\d+<>""\s*,\s*([A-Z]{1,3})\d+<>""\)\s*,\s*([A-Z]{1,3})\d+/([A-Z]{1,3})\d+\s*,\s*""\)$')


@dataclass
class SheetRow:
    row: int                 # 1-based Excel row
    values: dict             # header -> cached value
    verified: bool

    @property
    def key(self):
        v = self.values
        return (str(v.get("Ticker") or "").strip().upper(), str(v.get("Quarter") or "").strip(),
                str(v.get("Broker") or "").strip().upper())


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _evaluate(formula, cells, depth=0):
    f = formula.replace(" ", "")
    if ARITH.match(f):
        try:
            return eval(f[1:], {"__builtins__": {}})
        except Exception:
            return None
    m = RATIO.match(f)
    if m and depth < 2:
        a, b = (_cell(cells, c, depth + 1) for c in (m.group(3), m.group(4)))
        return a / b if a is not None and b else None
    return None


def _cell(cells, letter, depth):
    i = column_index_from_string(letter) - 1
    if i >= len(cells):
        return None
    value, formula = cells[i]
    if value is None and isinstance(formula, str) and formula.startswith("="):
        return _evaluate(formula, cells, depth)
    return _num(value)


def read_rows(path=TRACKER_XLSX):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    wf = openpyxl.load_workbook(path, read_only=True)
    ws, wsf = wb[RECO_SHEET], wf[RECO_SHEET]
    it, itf = ws.iter_rows(), wsf.iter_rows(values_only=True)
    header = [c.value for c in next(it)]
    next(itf)
    out = []
    for i, (cells, fcells) in enumerate(zip(it, itf), start=2):
        if not cells or cells[0].value in (None, ""):
            continue
        pairs = [(c.value, f) for c, f in zip(cells, fcells)]
        vals = {}
        for h, (v, f) in zip(header, pairs):
            if not h:
                continue
            if v is None and isinstance(f, str) and f.startswith("="):
                v = _evaluate(f, pairs)
            vals[h] = v
        fill = getattr(cells[0], "fill", None)
        rgb = None
        try:
            if fill is not None and fill.fill_type == "solid":
                rgb = fill.fgColor.rgb
        except Exception:
            rgb = None
        out.append(SheetRow(i, vals, rgb == VERIFIED))
    wb.close(); wf.close()
    return header, out
