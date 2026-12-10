"""Data errors found through the revision column (2026-12-10); each checked against the report's own tables."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import excel_writer as E
from sheet import read_rows

FIX = {  # report file -> {field: value}
    # Ambit 7 Nov 2025: EBITDA margin 72.7% / 74.4% / 75.8% / 76.6% (sheet had another ratio)
    "FY26Q2_MINDSPACE_AMBIT.pdf": {"EBITDA% Y0": 0.727, "EBITDA% Y1": 0.744, "EBITDA% Y2": 0.758},
    # Ambit FY26Q4: EBITDA margin 75.1% / 76.5% / 77.1%
    "FY26Q4_MINDSPACE_AMBIT.pdf": {"EBITDA% Y0": 0.751, "EBITDA% Y1": 0.765, "EBITDA% Y2": 0.771},
    # Ambit 5 Feb 2026: EPS 351/413 was group PAT incl. minorities; estimates box PAT ~= FY26Q2 report
    "FY26Q3_BAJAJFINSV_AMBIT.pdf": {"EPS Y0": 59.1, "EPS Y1": 70.1, "EPS Y2": 86.7},
    # Axis: EBITDA 403/462/595 on sales 2,020/2,356/2,765; 403/400/553 on 2,020/2,183/2,571
    "FY26Q4_DHANUKA_AXIS.pdf": {"EBITDA% Y0": 0.1995, "EBITDA% Y1": 0.1961, "EBITDA% Y2": 0.2152},
    "FY27Q1_DHANUKA_AXIS.pdf": {"EBITDA% Y0": 0.1995, "EBITDA% Y1": 0.1832, "EBITDA% Y2": 0.2151},
    # Ambit 19 Jan 2026: same pre-Ind AS 116 margin basis as the other Smartworks reports
    "FY26Q3_SMARTWORKS_AMBIT.pdf": {"EBITDA% Y0": -0.0461, "EBITDA% Y1": -0.0289, "EBITDA% Y2": 0.0398, "EBITDA% Y3": 0.1052},
    # Ambit FY27Q2: FY28 revenue 3,879 / margin 45% not in the report (other years fine) -> empty
    "FY27Q2_STARHEALTH_AMBIT.pdf": {"Rev. Y2": None, "EBITDA% Y2": None},
}
ROWS = {  # rows without a report file: (ticker, broker, quarter) -> {field: value}
    ("IEX", "AMBIT", "FY27Q1_CU"): {"EBITDA% Y0": 0.801, "EBITDA% Y1": 0.777, "EBITDA% Y2": 0.801},  # 0.008 typo
}

_, rows = read_rows()
ch = []
for r in rows:
    v = r.values
    for k, val in FIX.get(v.get("Report File"), {}).items():
        ch.append((r.row, k, val, "AI", v["Report File"]))
    for k, val in ROWS.get((v["Ticker"], v["Broker"], v["Quarter"]), {}).items():
        ch.append((r.row, k, val, "AI", ""))
bak, done = E.update_cells(ch, {})
print(bak, len(done), "cells")
for d in done:
    print(d)
