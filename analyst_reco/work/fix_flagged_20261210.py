"""Rows Sudhir flagged on 2026-12-10 (white: not verified; red ticker: wrong values). One-off, values checked against the PDFs.
Also blanks placeholder zeros (a 0 that stands for 'not available') in value columns."""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import excel_writer as E
from config import RECO_SHEET, TRACKER_XLSX

RUN = Path(__file__).with_name("runs") / "20261210_141522"

# value columns where a 0 means "not given" (GNPA/NNPA/credit cost can be a real 0, handled per row below)
ZERO_BLANK = ("Rev", "EBIT", "EBITDA%", "ROCE%", "EV/EBIT", "AUM", "EPS")

FIXED = {
    # Ambit 19 Jan 2026, consolidated income statement (Rs mn): EBIT 2,212 / 3,368 / 5,682 / 8,268; EBITDA 8,572 / 11,537 / 14,627
    "FY26Q3_SMARTWORKS_AMBIT.pdf": {"EBIT Y0": 221.2, "EBIT Y1": 336.8, "EBIT Y2": 568.2, "EBIT Y3": 826.8,
                                    "EBITDA% Y0": 0.624, "EBITDA% Y1": 0.648, "EBITDA% Y2": 0.666, "EBITDA% Y3": 0.679,
                                    "Rev. Y3": 2658.2, "EPS Y3": 24.0},
    # Ambit 2 Feb 2026, estimates FY26E-28E only (Rs bn): total income 169/201/238, PAT 52/68/83, EPS 60/80/97; excess RoE model
    "FY26Q3_CHOLAFIN_AMBIT.pdf": {"Rev Y0": None, "EBIT Y0": None, "EPS Y0": None,
                                  "Rev. Y1": 16900, "Rev. Y2": 20100, "Rev. Y3": 23800,
                                  "EBIT Y1": 5200, "EBIT Y2": 6800, "EBIT Y3": 8300, "EPS Y3": 97,
                                  "Fwd Multiple": "Excess return model"},
    # Ambit 6 Feb 2026: gross premium FY28E 3,498,304 mn, PAT 268,511 mn, EPS 42; appraisal value (EV + NPV of VNB)
    "FY26Q3_LICI_AMBIT.pdf": {"Rev. Y3": 349830.4, "EBIT Y3": 26851.1, "EPS Y3": 42,
                              "Fwd Multiple": "Appraisal value (EV + NPV of VNB)"},
}
# matched.json PDF values, except fields where the PDF table is a quarter / other basis (sheet kept)
FROM_PDF = {
    "FY26Q3_SPANDANA_MOSL.pdf": (),          # sheet row was a copy of the FY26Q4 report
    "FY26Q3_JIOFIN_MOSL.pdf": ("Rev Y0", "EBIT Y0", "ROCE% Y0", "ROCE% Y1", "ROCE% Y2", "EV/EBIT Y0"),
    "FY26Q3_TBOTEK_MOSL.pdf": ("Rev Y0", "EBIT Y0", "EBITDA% Y0", "EV/EBIT Y0"),
}
FWD_FIX = {"FY26Q3_SPANDANA_MOSL.pdf": "0.8x Dec'27E P/B", "FY26Q3_JIOFIN_MOSL.pdf": "SoTP (Mar'28E)",
           "FY26Q3_TBOTEK_MOSL.pdf": "28x FY28E P/E"}
NUM = lambda k: not k.startswith(("Ticker", "Quarter", "Broker", "Reco", "Analysts", "Fwd", "Date", "Report"))


def main():
    wb = openpyxl.load_workbook(TRACKER_XLSX)
    ws = wb[RECO_SHEET]
    hdr = [c.value for c in ws[1]]
    col = {h: i for i, h in enumerate(hdr) if h}
    rows = list(ws.iter_rows(min_row=2))

    def find(pred):
        return [r[0].row for r in rows if pred({h: r[i].value for h, i in col.items()})]

    by_file = {r[col["Report File"]].value: r[0].row for r in rows if r[col["Report File"]].value}
    changes, verified, delete = [], {}, []
    for f, vals in FIXED.items():
        for k, v in vals.items():
            changes.append((by_file[f], k, v, "AI", f))
        verified[by_file[f]] = ("AI", f)

    recs = {r["file"]: r for r in json.load(open(RUN / "matched.json", encoding="utf-8"))}
    for f, keep in FROM_PDF.items():
        r = recs[f]
        rown = find(lambda v: v["Ticker"] == r["sheet"]["Ticker"] and str(v["Quarter"]).startswith("FY26Q3")
                    and v["Broker"] == "MOSL" and not v.get("Report File"))
        assert len(rown) == 1, (f, rown)
        for k, v in r["pdf"].items():
            if k in col and k not in keep and k not in ("Ticker", "Quarter", "Broker", "Fwd Multiple") and v not in (None, ""):
                if k == "Date":
                    v = datetime.fromisoformat(str(v)[:10])
                elif NUM(k):
                    v = float(v)
                changes.append((rown[0], k, v, "AI", f))
        changes.append((rown[0], "Fwd Multiple", FWD_FIX[f], "AI", f))
        verified[rown[0]] = ("AI", f)

    # duplicate rows: SENORES copy becomes the 6 Feb 2026 company update (_1); TATACAP copy goes
    sen = find(lambda v: v["Ticker"] == "SENORES" and v["Quarter"] == "FY26Q3" and not v.get("Report File"))
    tc = find(lambda v: v["Ticker"] == "TATACAP" and v["Quarter"] == "FY26Q3" and not v.get("Report File"))
    assert len(sen) == 1 and len(tc) == 1, (sen, tc)
    for r in csv.DictReader(open(RUN / "new_rows.csv", encoding="utf-8-sig")):
        if r["file"] == "FY26Q3_SENORES_AMBIT_1.pdf":
            for k, v in r.items():
                if k in col and v not in (None, "") and k != "Ticker":
                    v = datetime.fromisoformat(v[:10]) if k == "Date" else float(v) if NUM(k) and k != "Quarter" else v
                    changes.append((sen[0], k, v, "AI", r["file"]))
            changes.append((sen[0], "Fwd Multiple", "16x FY28 EV/EBITDA", "AI", r["file"]))
            verified[sen[0]] = ("AI", r["file"])
    delete.append(tc[0])

    # TMCV FY26Q2 MOSL has no PDF in the folders: only its placeholder 0 goes
    for r in rows:
        v = {h: r[i].value for h, i in col.items()}
        allzero = v.get("Rev Y0") == 0
        for h, i in col.items():
            if r[i].value == 0 and "g%" not in h and (h.startswith(ZERO_BLANK) or allzero and h.startswith(("GNPA", "NNPA", "Cr. Cost"))):
                changes.append((r[0].row, h, None, "AI", ""))
    wb.close()

    bak, done = E.update_cells(changes, verified)
    print("backup", bak, len(done), "cells written")
    print("deleting duplicate row", delete)
    E.delete_rows(delete)


if __name__ == "__main__":
    main()
