"""Cross-check the yearly cash flow and balance sheet of result Excels against Screener's totals.

Usage:
    python check_annual_lines.py FILE.xlsx [FILE.xlsx ...] [--before SOURCE_DIR]

Prints a line for each year where
- the balance sheet check row is not zero
- operating, investing or financing cash flow differs from Screener's Data Sheet
- current plus deferred tax differs from Screener's tax
- a remainder row is negative, which usually means a line was typed with the wrong scope
With --before, also checks the files of the same name in SOURCE_DIR: net profit must be unchanged.
A flag is a prompt to look, not proof of an error: figures typed from an annual report can differ
from Screener after a restatement. Reads stored values, so recalculate the files first.
"""
import argparse
from pathlib import Path

import openpyxl

YEAR_ROW, BALANCE_CHECK, NET_INCOME, TOTAL_TAX = 404, 525, 344, 342
COLUMNS = range(12, 22)
# Data Sheet columns B to K hold the years of HistoricalData columns L to U
DATA_SHEET_OFFSET = 10
SCREENER_TAX = 29
CASH_FLOWS = {417: ("operating cash flow", 82), 425: ("investing cash flow", 83), 434: ("financing cash flow", 84)}
REMAINDERS = {453: "cash", 464: "other current assets", 468: "property, plant and equipment",
              508: "long-term debt", 513: "other non-current liabilities"}


def number(cell):
    return cell.value if isinstance(cell.value, (int, float)) else 0


def check(path, before=None):
    book = openpyxl.load_workbook(path, data_only=True)
    sheet, screener = book["HistoricalData"], book["Data Sheet"]
    earlier = openpyxl.load_workbook(before, data_only=True)["HistoricalData"] if before else None
    flags = []
    for column in COLUMNS:
        year = sheet.cell(YEAR_ROW, column).value

        def compare(name, value, expected, tolerance):
            if abs(value - expected) > tolerance:
                flags.append(f"{year} {name}: {value:.1f}, expected {expected:.1f}")

        compare("balance sheet check", number(sheet.cell(BALANCE_CHECK, column)), 0, 0.01)
        for row, (name, source) in CASH_FLOWS.items():
            compare(name, number(sheet.cell(row, column)),
                    number(screener.cell(source, column - DATA_SHEET_OFFSET)), 0.5)
        compare("tax", number(sheet.cell(TOTAL_TAX, column)),
                number(screener.cell(SCREENER_TAX, column - DATA_SHEET_OFFSET)), 0.5)
        for row, name in REMAINDERS.items():
            value = number(sheet.cell(row, column))
            if value < -1:
                flags.append(f"{year} {name} is negative: {value:.1f}")
        if earlier:
            compare("net profit changed", number(sheet.cell(NET_INCOME, column)),
                    number(earlier.cell(NET_INCOME, column)), 0.01)
    return flags


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    for path in args.files:
        before = args.before / path.name if args.before else None
        flags = check(path, before)
        print(f"{path.name}: {'ok' if not flags else ''}")
        for flag in flags:
            print(f"  {flag}")


if __name__ == "__main__":
    main()
