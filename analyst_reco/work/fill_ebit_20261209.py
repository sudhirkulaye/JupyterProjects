"""One-off (2026-12-09): EBIT blank on short-note rows (no D&A line in the PDF).
EBIT = Rev x EBITDA% - D&A, with D&A taken from the same broker's full report of the same base year;
banks/NBFCs: EBIT = PAT. Rows whose Rev matches a full report exactly take its EBIT (and EBITDA%)."""
import csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import excel_writer
from sheet import read_rows

DA_FROM = {5214: 2228, 5220: 2669, 5221: 2242, 5226: 2459, 5227: 2688, 5236: 2059, 5248: 4010}
COPY_FROM = {4823: 4323, 5229: 2050, 5250: 4069}
PAT = {5238: (3756.6, 5025.3, 6687.4)}          # FY26Q4_ABCAPITAL_AMBIT p47, PAT - Consolidated (Rs mn / 10)
REV = ("Rev Y0", "Rev. Y1", "Rev. Y2")


def main():
    _, rows = read_rows()
    v = {r.row: r.values for r in rows}
    changes, log = [], []
    def put(row, h, val, why):
        val = round(val, 4 if h.startswith("EBITDA%") else 1)
        changes.append((row, h, val, "AI", v[row].get("Report File") or ""))
        log.append([row, v[row]["Ticker"], v[row]["Quarter"], v[row]["Broker"], h, v[row].get(h), val, why])
    for row, ref in DA_FROM.items():
        for i in range(3):
            m, rv = v[row][f"EBITDA% Y{i}"], v[row][REV[i]]
            da = v[ref][REV[i]] * v[ref][f"EBITDA% Y{i}"] - v[ref][f"EBIT Y{i}"]
            put(row, f"EBIT Y{i}", rv * m - da, f"Rev x EBITDA% - D&A {da:.1f} (row {ref}, same broker)")
    for row, ref in COPY_FROM.items():
        for i in range(3):
            put(row, f"EBIT Y{i}", v[ref][f"EBIT Y{i}"], f"same estimates as row {ref}")
            if v[row].get(f"EBITDA% Y{i}") in (None, ""):
                put(row, f"EBITDA% Y{i}", v[ref][f"EBITDA% Y{i}"], f"same estimates as row {ref}")
    for row, pats in PAT.items():
        for i, p in enumerate(pats):
            put(row, f"EBIT Y{i}", p, "PAT from the PDF")
            put(row, f"EBITDA% Y{i}", p / v[row][REV[i]], "PAT / revenue")
    for x in log: print(x)
    if "--apply" in sys.argv:
        bak, done = excel_writer.update_cells(changes, {})
        print("backup", bak, len(done), "cells")
        with open(Path(__file__).parent / "fill_ebit_20261209.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(["sheet row", "ticker", "quarter", "broker", "field", "old", "new", "how"]); w.writerows(log)


if __name__ == "__main__":
    main()
