"""Append rows to AnalystsReco with openpyxl, after a timestamped backup.

Each new row copies the number formats and styles of the last data row; the growth columns (headers ending
in 'g%') get that row's formula with the row number changed. The Ticker cell gets the solid yellow fill that
the consensus loader (YcBrokerViews) reads as 'entered and checked'.
Optional extra columns at the far right (consumers read the sheet by header name, so these do not move anything):
  Y3 columns ('Rev. Y3', 'EBIT Y3', 'EBITDA% Y3', 'EPS Y3') and 'Source' (auto / AI) with the file name.
"""
import copy
import re
import shutil
from datetime import datetime
from pathlib import Path

import openpyxl
from openpyxl.styles import PatternFill

from config import BACKUP_DIR, RECO_SHEET, TRACKER_XLSX

YELLOW = PatternFill(fill_type="solid", fgColor="FFFFFF00", bgColor="FFFFFF00")
Y3_HEADERS = ["Rev. Y3", "EBIT Y3", "EBITDA% Y3", "EPS Y3"]
SOURCE_HEADERS = ["Source", "Report File"]


def excel_is_open(path=TRACKER_XLSX):
    return (Path(path).parent / ("~$" + Path(path).name)).exists()


def backup(path=TRACKER_XLSX):
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    dst = BACKUP_DIR / f"{Path(path).stem}_{datetime.now():%Y%m%d_%H%M%S}{Path(path).suffix}"
    shutil.copy2(path, dst)
    return dst


def append_rows(rows, path=TRACKER_XLSX, add_y3=False, add_source=False, mark_verified=True):
    """rows: list of dicts header -> value (plus 'Source', 'Report File'). Returns (backup path, first row, last row)."""
    if excel_is_open(path):
        raise RuntimeError(f"{Path(path).name} is open in Excel (lock file found): close it and run again")
    bak = backup(path)
    wb = openpyxl.load_workbook(path)
    ws = wb[RECO_SHEET]
    header = [c.value for c in ws[1]]
    for want, extra in ((add_y3, Y3_HEADERS), (add_source, SOURCE_HEADERS)):
        if want:
            for h in extra:
                if h not in header:
                    c = ws.cell(row=1, column=len(header) + 1, value=h)
                    c._style = copy.copy(ws.cell(row=1, column=len(header))._style)
                    header.append(h)
    col = {h: i + 1 for i, h in enumerate(header) if h}
    last = ws.max_row
    while last > 1 and ws.cell(row=last, column=1).value in (None, ""):
        last -= 1
    tmpl = last
    first_new = last + 1
    for k, row in enumerate(rows):
        r = first_new + k
        for h, c in col.items():
            src = ws.cell(row=tmpl, column=c)
            dst = ws.cell(row=r, column=c)
            dst._style = copy.copy(src._style)
            if h.endswith("g%") and isinstance(src.value, str) and src.value.startswith("="):
                dst.value = re.sub(rf"(?<![A-Z0-9])([A-Z]{{1,3}}){tmpl}(?![0-9])", rf"\g<1>{r}", src.value)
            elif h in row:
                dst.value = row[h]
        if h_ext := [h for h in Y3_HEADERS + SOURCE_HEADERS if h in col]:
            for h in h_ext:
                ref = col.get(h.replace("Y3", "Y2"))
                if ref:
                    ws.cell(row=r, column=col[h]).number_format = ws.cell(row=tmpl, column=ref).number_format
        tick = ws.cell(row=r, column=col["Ticker"])
        tick.fill = copy.copy(YELLOW) if mark_verified and row.get("Source") != "UNVERIFIED" else PatternFill(fill_type=None)
    tmp = Path(path).with_name(Path(path).stem + "_writing.xlsx")
    wb.save(tmp)
    wb.close()
    shutil.move(tmp, path)
    return bak, first_new, first_new + len(rows) - 1
