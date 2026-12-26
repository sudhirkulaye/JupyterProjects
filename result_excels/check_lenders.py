"""Cross-check the ModelBFSI sheet of filled lender Excels.

Usage:
    python check_lenders.py FILE.xlsx [FILE.xlsx ...]

Prints a line for each figure that does not agree:
- loan mix lines against Total Retail, Corporate Total and Total Loans
- profit after tax against profit before tax less tax
- yearly income lines against the sum of four quarters, yearly balances against the fourth quarter
A flag is a prompt to look, not proof of an error: minority interest, restated quarters and
part-reported loan mixes also show up. Reads stored values, so recalculate the files first.
"""
import argparse
from pathlib import Path

import openpyxl

YEAR_LABELS, QUARTER_LABELS = 6, 133
COLUMNS = range(9, 22)
FLOWS = (139, 144, 145, 147, 149, 151, 153, 154)
BALANCES = (185, 187, 194, 195, 196, 197, *range(220, 238))
PERCENTAGES = (196, 197)


def annual_row(row):
    """Yearly row for a quarterly row of ModelBFSI."""
    return row - (128 if 185 <= row <= 209 else 127)


def check(path):
    book = openpyxl.load_workbook(path, data_only=True)
    if "ModelBFSI" not in book.sheetnames:
        return
    sheet, name = book["ModelBFSI"], path.stem

    def value(row, column):
        cell = sheet.cell(row, column).value
        return cell if isinstance(cell, (int, float)) else None

    def report(period, what, typed, expected, tolerance):
        if typed and expected and abs(typed - expected) > max(3, tolerance * abs(typed)):
            print(f"{name} {period} {what}: typed {typed:,.1f}, expected {expected:,.1f}")

    for labels, to_row in ((QUARTER_LABELS, lambda r: r), (YEAR_LABELS, annual_row)):
        for column in COLUMNS:
            period = sheet.cell(labels, column).value

            def at(row):
                return value(to_row(row), column)

            retail, agri, corporate, total = at(220), at(229), at(230), at(237)
            report(period, "Total Retail", retail, sum(at(r) or 0 for r in range(221, 229)), .004)
            report(period, "Corporate Total", corporate, sum(at(r) or 0 for r in range(231, 237)), .004)
            if retail and corporate:
                report(period, "Total Loans", total, retail + corporate + (agri or 0), .004)
            before_tax, tax, after_tax = at(151), at(153), at(154)
            if None not in (before_tax, tax, after_tax):
                report(period, "Profit after tax", after_tax, before_tax - tax, .02)

    quarters = {sheet.cell(QUARTER_LABELS, c).value: c for c in COLUMNS}
    for column in COLUMNS:
        year = sheet.cell(YEAR_LABELS, column).value
        columns = [quarters.get(f"{year}Q{n}") for n in range(1, 5)]
        if None in columns:
            continue
        for row in FLOWS + BALANCES:
            typed = value(annual_row(row), column)
            figures = [value(row, c) for c in columns]
            if typed is None or None in (figures if row in FLOWS else figures[3:]):
                continue
            expected = sum(figures) if row in FLOWS else figures[3]
            if abs(expected - typed) > max(.03 * abs(typed), .0003 if row in PERCENTAGES else 6):
                what = sheet.cell(row, 3).value or sheet.cell(row, 4).value or f"row {row}"
                print(f"{name} {year} {what}: year {typed:,.4g}, quarters {expected:,.4g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", type=Path, nargs="+")
    for path in parser.parse_args().files:
        check(path)


if __name__ == "__main__":
    main()
