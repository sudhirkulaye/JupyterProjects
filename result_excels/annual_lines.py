"""Turn annual report figures into the data file read by fill_additional_data.py.

Usage:
    python annual_lines.py ANNUAL.json SOURCE_DIR DATA.json --quarter FY27Q2

ANNUAL.json maps ticker -> fiscal year -> HistoricalData row -> figure in Rs crore, e.g.
    {"TICKER": {"FY26": {"409": 100.0, "421": -50.0}}}
Rows 404-525 of HistoricalData hold the cash flow and balance sheet. A typed figure replaces the
formula that reads Screener's Data Sheet for that year; the "other" rows are remainders, so the
totals still equal Screener's.

- Figures already typed in a workbook are kept and listed, never overwritten.
- Where deferred tax (row 341) is typed, current tax (row 340) becomes Screener's tax less that
  figure. Otherwise the same tax would count twice.
"""
import argparse
import json
import re
from pathlib import Path

import openpyxl
from openpyxl.utils import get_column_letter

SHEET = "HistoricalData"
YEAR_ROW = 404
YEAR_COLUMNS = range(12, 22)
FIRST_ROW, LAST_ROW = 409, 521
CURRENT_TAX, DEFERRED_TAX = 340, 341
SCREENER_TAX = re.compile(r"^=IFERROR\(('Data Sheet'!\$?[A-Z]+\$?29), ?0\)$")


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def tax_cells(sheet):
    """Current tax formulas that still count the typed deferred tax a second time."""
    cells = {}
    for column in YEAR_COLUMNS:
        letter = get_column_letter(column)
        formula = sheet[f"{letter}{CURRENT_TAX}"].value
        match = SCREENER_TAX.match(formula) if isinstance(formula, str) else None
        deferred = sheet[f"{letter}{DEFERRED_TAX}"].value
        if match and is_number(deferred) and deferred:
            cells[f"{letter}{CURRENT_TAX}"] = f"=IFERROR({match[1]}-SUM({letter}{DEFERRED_TAX}), 0)"
    return cells


def annual_cells(path, years):
    """Cells to write for one workbook, and the typed figures left as they are."""
    sheet = openpyxl.load_workbook(path)[SHEET]
    labels = openpyxl.load_workbook(path, data_only=True)[SHEET]
    columns = {labels.cell(YEAR_ROW, c).value: get_column_letter(c) for c in YEAR_COLUMNS}
    cells, kept = tax_cells(sheet), []
    for year, figures in years.items():
        if year not in columns:
            raise ValueError(f"{path.name}: no column for {year}")
        for row, figure in figures.items():
            if not FIRST_ROW <= int(row) <= LAST_ROW:
                raise ValueError(f"{path.name}: row {row} is not a cash flow or balance sheet row")
            address = f"{columns[year]}{row}"
            present = sheet[address].value
            if is_number(present):
                if present != figure:
                    kept.append(f"{address} {present} (new {figure})")
            else:
                cells[address] = figure
    return cells, kept


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("annual", type=Path)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--quarter", required=True, help="quarter in the file names, e.g. FY27Q2")
    args = parser.parse_args()

    result = {}
    for ticker, years in json.loads(args.annual.read_text(encoding="utf-8")).items():
        cells, kept = annual_cells(args.source_dir / f"{ticker}_{args.quarter}.xlsx", years)
        for line in kept:
            print(f"{ticker}: kept {line}")
        if cells:
            result[ticker] = {"quarter": args.quarter, "sources": ["annual report or results filing"],
                              "rows": [{"sheet": SHEET, "cells": cells}]}
        print(f"{ticker}: {len(cells)} cells")
    args.data.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
