"""Fill additional data into quarterly result Excels (sheets HistoricalData and ModelBFSI).

Usage:
    python fill_additional_data.py DATA.json SOURCE_DIR OUTPUT_DIR [--soffice PATH]

DATA.json maps ticker -> {"quarter": "FY27Q2", "sources": [...], "rows": [...]}.
Each row is
    {"row": 14, "name": "Mobile", "actual": "Mobile Services India", "note": "approx: ...",
     "unit": "(MW)", "fmt": "int|dec1|dec2|pct", "q_row": 98,
     "a": {"FY26": 1.0}, "q": {"FY27Q2": 1.0}}
"a" is written in the annual row, "q" in the quarterly row q_row. A row with "head": true is a
block title (column C). Generic name goes in C/D, the company's own name in F, the scope
note in G and the unit in H. "link": true makes quarterly names formulas, as in the segment rows.
Column widths and print settings are never changed: the books are printed.
"names_only": true changes the names of a row and leaves its numbers alone.
A period with the value null empties that cell.
"sheet": "ModelBFSI" writes to the lender sheet; names already in the template are left alone there.
{"sheet": "Assumptions&Scenario", "cells": {"K43": 10000000}} sets single cells, e.g. the volume unit.

The workbook XML is edited directly because openpyxl drops the form controls of the template.
SOURCE_DIR is only read; the filled copy is written to OUTPUT_DIR under the same file name.
If LibreOffice is available the stored results of dependent formulas are refreshed as well,
because the website reads stored results.
"""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import openpyxl
from lxml import etree
from openpyxl.utils.datetime import to_excel

NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
Q = "{%s}" % NS
COLS = "JKLMNOPQRSTU"
# To the right of the printed area (B to V) and the forecast columns (up to AH)
OWN_NAME_COL, NOTE_COL = "AJ", "AN"
MAIN_SHEET = "HistoricalData"
# Rows holding the year and quarter labels of each sheet
LABEL_ROWS = {MAIN_SHEET: (6, 90), "ModelBFSI": (6, 133)}
FORMATS = {
    "int": r'_(* #,##0_);_(* \(#,##0\);_(* "-"??_);_(@_)',
    "dec1": r'_(* #,##0.0_);_(* \(#,##0.0\);_(* "-"??_);_(@_)',
    "dec2": r'_(* #,##0.00_);_(* \(#,##0.00\);_(* "-"??_);_(@_)',
    "pct": r'_(* 0.0%_);_(* \-0.0%_);_(* "-"??_);_(@_)',
}


def col_number(ref):
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n


class Sheet:
    def __init__(self, xml):
        self.root = etree.fromstring(xml)
        self.data = self.root.find(Q + "sheetData")
        self.rows = {int(r.get("r")): r for r in self.data}

    def row(self, number):
        if number not in self.rows:
            row = etree.Element(Q + "row", r=str(number))
            later = [n for n in self.rows if n > number]
            if later:
                self.rows[min(later)].addprevious(row)
            else:
                self.data.append(row)
            self.rows[number] = row
        return self.rows[number]

    def find(self, ref):
        row = self.rows.get(int(re.search(r"\d+", ref).group(0)))
        if row is not None:
            for cell in row:
                if cell.get("r") == ref:
                    return cell
        return None

    def cell(self, ref):
        cell = self.find(ref)
        if cell is not None:
            return cell
        row = self.row(int(re.search(r"\d+", ref).group(0)))
        row.attrib.pop("spans", None)
        cell = etree.Element(Q + "c", r=ref)
        for other in row:
            if col_number(other.get("r")) > col_number(ref):
                other.addprevious(cell)
                break
        else:
            row.append(cell)
        return cell

    def set(self, ref, value, style=None):
        """Write a typed value; a string starting with '=' is a formula."""
        cell = self.cell(ref)
        for child in list(cell):
            cell.remove(child)
        for attr in ("t", "cm"):
            cell.attrib.pop(attr, None)
        if style is not None:
            cell.set("s", str(style))
        if value is None:
            return
        if isinstance(value, str) and value.startswith("="):
            etree.SubElement(cell, Q + "f").text = value[1:]
        elif isinstance(value, str):
            cell.set("t", "inlineStr")
            etree.SubElement(etree.SubElement(cell, Q + "is"), Q + "t").text = value
        else:
            etree.SubElement(cell, Q + "v").text = repr(value)

    def set_result(self, ref, value):
        """Replace the stored result of a formula and keep the formula."""
        cell = self.find(ref)
        if cell is None or cell.find(Q + "f") is None:
            return
        old = cell.find(Q + "v")
        if old is not None:
            cell.remove(old)
        cell.attrib.pop("t", None)
        if value is None:
            value = ""
        if isinstance(value, datetime):
            value = to_excel(value)  # dates are stored as day numbers
        if not isinstance(value, (int, float, str)):
            raise TypeError(f"{ref}: unexpected result {value!r}")
        if isinstance(value, bool):
            cell.set("t", "b")
            value = int(value)
        elif isinstance(value, str):
            cell.set("t", "e" if value.startswith("#") else "str")
        etree.SubElement(cell, Q + "v").text = str(value)

    def xml(self):
        return etree.tostring(self.root, xml_declaration=True, encoding="UTF-8", standalone=True)


class Styles:
    """Adds cell formats copied from an existing one."""

    def __init__(self, xml):
        self.root = etree.fromstring(xml)
        self.xfs = self.root.find(Q + "cellXfs")
        self.cache = {}

    def number_format(self, code):
        formats = self.root.find(Q + "numFmts")
        for item in formats:
            if item.get("formatCode") == code:
                return item.get("numFmtId")
        new_id = str(max([163] + [int(i.get("numFmtId")) for i in formats]) + 1)
        etree.SubElement(formats, Q + "numFmt", numFmtId=new_id, formatCode=code)
        formats.set("count", str(len(formats)))
        return new_id

    def like(self, base, code):
        key = (base, code)
        if key not in self.cache:
            xf = etree.fromstring(etree.tostring(self.xfs[int(base)]))
            xf.set("numFmtId", self.number_format(code))
            xf.set("applyNumberFormat", "1")
            self.xfs.append(xf)
            self.xfs.set("count", str(len(self.xfs)))
            self.cache[key] = str(len(self.xfs) - 1)
        return self.cache[key]

    def xml(self):
        return etree.tostring(self.root, xml_declaration=True, encoding="UTF-8", standalone=True)


def sheet_paths(parts):
    book = etree.fromstring(parts["xl/workbook.xml"])
    rels = etree.fromstring(parts["xl/_rels/workbook.xml.rels"])
    target = {r.get("Id"): r.get("Target") for r in rels}
    return {s.get("name"): "xl/" + target[s.get("{%s}id" % REL)].lstrip("/").replace("xl/", "")
            for s in book.find(Q + "sheets")}


def labels(path, sheet_name):
    sheet = openpyxl.load_workbook(path, data_only=True, read_only=True)[sheet_name]
    found = []
    for row in LABEL_ROWS[sheet_name]:
        values = next(sheet.iter_rows(min_row=row, max_row=row, min_col=10, max_col=21, values_only=True))
        found.append({v: c for v, c in zip(values, COLS) if v})
    return found


def template_styles(main):
    """Cell formats of the template, taken from the segment block of HistoricalData."""
    cells = {"text": "D14", "number": "J14", "title": "C13", "unit": "H13", "formula": "D98"}
    return {name: main.find(ref).get("s") for name, ref in cells.items()}


def fill(sheet, styles, template, rows, years, quarters):
    text, number, title, unit_style, formula = (
        template[k] for k in ("text", "number", "title", "unit", "formula"))

    def names(row_number, item, linked_to=None):
        name_col = "C" if item.get("head") else "D"
        if linked_to:
            for col in (OWN_NAME_COL, NOTE_COL):
                sheet.set(f"{col}{row_number}",
                          f'=IF({col}{linked_to}="","",{col}{linked_to})', formula)
            cell = sheet.find(f"{name_col}{row_number}")
            if name_col == "D" and item.get("name") and (cell is None or len(cell) == 0):
                sheet.set(f"D{row_number}", f"=D{linked_to}", formula)
                if item.get("unit"):
                    sheet.set(f"H{row_number}", item["unit"], unit_style)
            return
        if "name" in item:
            sheet.set(f"{name_col}{row_number}", item["name"], title if item.get("head") else text)
        if not item.get("head"):
            for col, key in ((OWN_NAME_COL, "actual"), (NOTE_COL, "note")):
                if item.get(key):
                    sheet.set(f"{col}{row_number}", item.get(key), text)
        if item.get("unit"):
            sheet.set(f"H{row_number}", item["unit"], unit_style)

    def values(row_number, data, positions, fmt):
        style = styles.like(number, FORMATS[fmt])
        for period in data:
            if period not in positions:
                raise ValueError(f"row {row_number}: no column for {period}")
        for period, col in positions.items():
            cell = sheet.find(f"{col}{row_number}")
            if period in data:
                # Cells already in the template keep their own input format.
                sheet.set(f"{col}{row_number}", data[period], style if cell is None else cell.get("s"))
            elif cell is None:
                sheet.set(f"{col}{row_number}", None, style)

    for item in rows:
        annual, quarterly, fmt = item.get("row"), item.get("q_row"), item.get("fmt", "int")
        if annual:
            names(annual, item)
        if quarterly:
            names(quarterly, item, annual if item.get("link") else None)
        if item.get("head") or item.get("names_only"):
            continue
        if annual:
            values(annual, item.get("a", {}), years, fmt)
        if quarterly:
            values(quarterly, item.get("q", {}), quarters, fmt)


def write_book(parts, order, path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as out:
        for name in order:
            out.writestr(name, parts[name])


def recalculated(path, soffice):
    """Values of all cells after a full LibreOffice recalculation."""
    with tempfile.TemporaryDirectory() as tmp:
        # LibreOffice trusts stored results, so remove them to force the calculation.
        with zipfile.ZipFile(path) as book:
            order = book.namelist()
            parts = {n: book.read(n) for n in order}
        for name in sheet_paths(parts).values():
            sheet = Sheet(parts[name])
            for cell in sheet.data.iter(Q + "c"):
                value = cell.find(Q + "v")
                if cell.find(Q + "f") is not None and value is not None:
                    cell.remove(value)
            parts[name] = sheet.xml()
        bare = Path(tmp) / "bare.xlsx"
        write_book(parts, order, bare)
        subprocess.run([soffice, f"-env:UserInstallation=file://{tmp}/profile", "--headless",
                        "--convert-to", "xlsx:Calc MS Excel 2007 XML", "--outdir", f"{tmp}/done", str(bare)],
                       check=True, capture_output=True, timeout=300)
        book = openpyxl.load_workbook(Path(tmp) / "done" / "bare.xlsx", data_only=True)
        return {ws.title: {c.coordinate: c.value for r in ws.iter_rows() for c in r if c.value is not None}
                for ws in book}


def different(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) > 1e-9 * max(1, abs(a), abs(b))
    return a != b


def refresh_results(parts, source, output, soffice):
    """Update stored results only where our entries changed them."""
    before, after = recalculated(source, soffice), recalculated(output, soffice)
    changed = 0
    for name, path in sheet_paths(parts).items():
        old, new = before.get(name, {}), after.get(name, {})
        refs = {r for r in set(old) | set(new) if different(old.get(r), new.get(r))}
        sheet = Sheet(parts[path])
        # Formulas we typed have no stored result yet, even when it equals the earlier value.
        refs |= {c.get("r") for c in sheet.data.iter(Q + "c")
                 if c.find(Q + "f") is not None and c.find(Q + "v") is None and new.get(c.get("r")) is not None}
        if not refs:
            continue
        for ref in refs:
            sheet.set_result(ref, new.get(ref))
        parts[path] = sheet.xml()
        changed += len(refs)
    return changed


def process(ticker, spec, source_dir, output_dir, soffice):
    source = Path(source_dir) / f"{ticker}_{spec['quarter']}.xlsx"
    output = Path(output_dir) / source.name
    if output.resolve() == source.resolve():
        raise ValueError("output folder must differ from the source folder")
    with zipfile.ZipFile(source) as book:
        order = book.namelist()
        parts = {n: book.read(n) for n in order}
    paths, styles = sheet_paths(parts), Styles(parts["xl/styles.xml"])
    template = template_styles(Sheet(parts[paths[MAIN_SHEET]]))
    for name in LABEL_ROWS:
        rows = [r for r in spec["rows"] if r.get("sheet", MAIN_SHEET) == name]
        if rows:
            sheet = Sheet(parts[paths[name]])
            fill(sheet, styles, template, rows, *labels(source, name))
            parts[paths[name]] = sheet.xml()
    for item in spec["rows"]:
        if "cells" in item:
            sheet = Sheet(parts[paths[item["sheet"]]])
            for ref, value in item["cells"].items():
                sheet.set(ref, value)
            parts[paths[item["sheet"]]] = sheet.xml()
    parts["xl/styles.xml"] = styles.xml()
    book_xml = etree.fromstring(parts["xl/workbook.xml"])
    book_xml.find(Q + "calcPr").set("fullCalcOnLoad", "1")
    parts["xl/workbook.xml"] = etree.tostring(book_xml, xml_declaration=True, encoding="UTF-8", standalone=True)
    # New formulas are missing from the calculation chain; Excel rebuilds it when absent.
    if "xl/calcChain.xml" in parts:
        del parts["xl/calcChain.xml"]
        order.remove("xl/calcChain.xml")
        for name, tag in (("[Content_Types].xml", "PartName"), ("xl/_rels/workbook.xml.rels", "Target")):
            tree = etree.fromstring(parts[name])
            for node in list(tree):
                if (node.get(tag) or "").endswith("calcChain.xml"):
                    tree.remove(node)
            parts[name] = etree.tostring(tree, xml_declaration=True, encoding="UTF-8", standalone=True)
    write_book(parts, order, output)
    changed = 0
    if soffice:
        changed = refresh_results(parts, source, output, soffice)
        write_book(parts, order, output)
    print(f"{ticker}: {len(spec['rows'])} rows written, {changed} dependent cells refreshed")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data")
    parser.add_argument("source_dir")
    parser.add_argument("output_dir")
    parser.add_argument("--only", nargs="*", help="tickers to process")
    parser.add_argument("--soffice", default=shutil.which("soffice"))
    args = parser.parse_args()
    if not args.soffice:
        print("LibreOffice not found: open and save each file in Excel to refresh stored results")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    specs = json.loads(Path(args.data).read_text(encoding="utf-8"))
    for ticker, spec in specs.items():
        if not args.only or ticker in args.only:
            process(ticker, spec, args.source_dir, args.output_dir, args.soffice)


if __name__ == "__main__":
    main()
