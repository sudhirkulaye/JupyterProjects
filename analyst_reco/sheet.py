"""Read the AnalystsReco sheet (values + yellow 'verified' flag)."""
from dataclasses import dataclass

import openpyxl

from config import RECO_SHEET, TRACKER_XLSX

VERIFIED = "FFFFFF00"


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


def read_rows(path=TRACKER_XLSX):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[RECO_SHEET]
    it = ws.iter_rows()
    header = [c.value for c in next(it)]
    out = []
    for i, cells in enumerate(it, start=2):
        if not cells or cells[0].value in (None, ""):
            continue
        vals = {h: c.value for h, c in zip(header, cells) if h}
        fill = getattr(cells[0], "fill", None)
        rgb = None
        try:
            if fill is not None and fill.fill_type == "solid":
                rgb = fill.fgColor.rgb
        except Exception:
            rgb = None
        out.append(SheetRow(i, vals, rgb == VERIFIED))
    wb.close()
    return header, out
