"""One-off (Sudhir, 2026-12-09): drop the Methodology column (AMBIT only) after carrying its basis into
Fwd Multiple where that is blank; keep formulas only in the g% columns (others become their values);
EBITDA% cells lose their purple fill."""
import re
import sys
from pathlib import Path

import openpyxl
from openpyxl.styles import PatternFill
from openpyxl.utils import get_column_letter, column_index_from_string

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import excel_writer
from config import RECO_SHEET, TRACKER_XLSX
from fields import valuation_basis
from sheet import _evaluate

REF = re.compile(r'(?<![A-Za-z_$"])(\$?)([A-Z]{1,3})(\$?)(\d+)(?![\d(])')


def basis(text):
    t = " ".join(str(text).split())
    head = t[:120]
    if re.search(r"excess (roe|return|earnings)", t, re.I):
        return "Excess return model"
    if re.search(r"appraisal value", t, re.I):
        return "Appraisal value"
    m = re.search(r"(\d+(?:\.\d+)?x) of (TTM )?(consolidated )?NAV", t, re.I)
    if m:
        return f"{m.group(1)} TTM NAV"
    if re.search(r"sum-of-(the-)?parts|\bso ?tp\b", head, re.I):
        return "SoTP"
    if re.search(r"\bDCF\b|discounted cash flow", head, re.I):
        v = valuation_basis(t)
        return v if v and re.search(r"\d", v) and "impl" in t.lower() else "DCF"
    return valuation_basis(t)


def shift_formula(f, removed):
    def sub(m):
        col = column_index_from_string(m.group(2))
        if col > removed:
            col -= 1
        return f"{m.group(1)}{get_column_letter(col)}{m.group(3)}{m.group(4)}"
    return REF.sub(sub, f)


def main():
    if excel_writer.excel_is_open():
        sys.exit("workbook is open in Excel: close it first")
    bak = excel_writer.backup()
    wb = openpyxl.load_workbook(TRACKER_XLSX)
    ws = wb[RECO_SHEET]
    wv = openpyxl.load_workbook(TRACKER_XLSX, data_only=True)[RECO_SHEET]
    hdr = [c.value for c in ws[1]]
    col = {h: i + 1 for i, h in enumerate(hdr) if h}
    keep_formula = {h for h in hdr if h and h.endswith("g%")}
    meth, fwd = col["Methodology"], col["Fwd Multiple"]
    filled, converted, unresolved = [], 0, []
    no_fill = PatternFill(fill_type=None)
    for r in range(2, ws.max_row + 1):
        if ws.cell(r, 1).value in (None, ""):
            continue
        m = ws.cell(r, meth).value
        if m not in (None, "") and ws.cell(r, fwd).value in (None, ""):
            b = basis(m)
            if b:
                ws.cell(r, fwd).value = b
                filled.append((r, ws.cell(r, 1).value, b))
        cells = [(wv.cell(r, c).value, ws.cell(r, c).value) for c in range(1, len(hdr) + 1)]
        for h, c in col.items():
            cell = ws.cell(r, c)
            if h.startswith("EBITDA%"):
                cell.fill = no_fill
            v = cell.value
            if h in keep_formula or not (isinstance(v, str) and v.startswith("=")):
                continue
            cached = wv.cell(r, c).value
            if cached is None or (isinstance(cached, str) and cached.startswith("#")):
                cached = _evaluate(v, cells)
            if cached is None:
                unresolved.append((r, h, v))
            cell.value = cached
            converted += 1
    widths = {i: ws.column_dimensions[get_column_letter(i)].width for i in range(meth, len(hdr) + 1)}
    ws.delete_cols(meth)
    for i in range(meth, len(hdr)):
        ws.column_dimensions[get_column_letter(i)].width = widths.get(i + 1)
    shifted = 0
    for row in ws.iter_rows(min_row=2):
        for c in row:
            if isinstance(c.value, str) and c.value.startswith("="):
                new = shift_formula(c.value, meth)
                if new != c.value:
                    c.value = new; shifted += 1
    ws.auto_filter.ref = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"
    excel_writer._save(wb, TRACKER_XLSX)
    print(f"backup {bak}\nFwd Multiple filled from Methodology: {len(filled)}; formulas turned into values: {converted}"
          f" ({len(unresolved)} left blank); g% formulas re-pointed: {shifted}")
    for x in filled: print("  fwd", x)
    for x in unresolved[:30]: print("  blank", x)


if __name__ == "__main__":
    main()
