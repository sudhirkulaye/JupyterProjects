"""Write SOURCE_NOTES.md: where each additional parameter of the result Excels comes from.

Usage:
    python source_notes.py GUIDE.json OUTPUT.md DATA.json [DATA.json ...]

DATA.json files are the inputs of fill_additional_data.py: names, notes, units and periods come
from there. GUIDE.json holds the industry groups with their peers, and where to look per stock:
    {"groups": [{"industry": "Telecom", "name": "TELECOM", "peers": ["TICKER"]}],
     "stocks": {"TICKER": {"doc": "...", "url": "...", "tip": "...",
        "where": [["Subscribers/Mobile", "Section 4.2, p.17"], ["", "default section"]],
        "changes": [["2026-12-26", "New", "FY27Q2", "Data centre segment"]]}}}
The first "where" key found in "Block/Generic name" wins. "changes" is the dated log of new and
discontinued parameters; lines whose note says "not reported from" are added to it.
Standard Screener data is not listed.
"""
import argparse
import json
import re
from pathlib import Path

HISTORY = "HistoricalData"
BLOCKS = {range(14, 24): "Segments", range(27, 35): "Geography", range(98, 108): "Segments", range(111, 119): "Geography"}
LENDER_ROWS = {10: "Interest Income", 11: "Interest Expense", 12: "Net Interest Income", 15: "Net Interest Margin",
               17: "Other Income", 18: "Total Income", 20: "Pre Provision Profit", 22: "Provision",
               24: "Profit before Tax", 26: "Tax", 27: "Standalone Profit", 57: "Deposits", 59: "Loans / AUM",
               64: "Slippages", 65: "Slippages %", 66: "GNPA", 67: "NNPA", 68: "GNPA %", 69: "NNPA %", 71: "PCR",
               62: "Net Disbursement", 72: "Cost to Core Income", 73: "CASA", 74: "Tier 1 Capital", 76: "RoA", 77: "RoE", 79: "Branches", 80: "ATM", 81: "Employees",
               93: "Total Retail", 94: "Home Loans", 95: "Loan against Property", 96: "Auto / Vehicle", 97: "Gold Loans",
               98: "Other Secured Retail", 99: "Personal Loans", 100: "Credit Card", 101: "Other Unsecured Retail",
               102: "Agri Loans", 103: "Corporate Total", 104: "Commercial Transportation", 105: "Microfinance",
               106: "Business Banking / SME", 107: "Emerging Corporates", 108: "Corporate and Wholesale",
               109: "Other Non-Retail", 110: "Total Loans"}


def lines_of(spec):
    """One entry per parameter: block, generic name, own name, note, unit, last quarter."""
    heads = {row: item for item in spec["rows"] if item.get("head") and item.get("sheet", HISTORY) == HISTORY
             for row in (item.get("row"), item.get("q_row")) if row}
    block, unit = "", ""
    for item in spec["rows"]:
        if item.get("names_only") or "cells" in item:
            continue
        typed = [v for part in ("a", "q") for v in item.get(part, {}).values() if v is not None]
        if typed and all(isinstance(v, str) and v.startswith("=") for v in typed):
            continue  # calculated line, no source needed
        row = item.get("row") or item.get("q_row")
        if item.get("head"):
            block, unit = item.get("name", block), item.get("unit") or ""
            continue
        if item.get("sheet", HISTORY) != HISTORY:
            block_name, name = "Loan mix" if 93 <= row <= 110 else "Lender data", LENDER_ROWS.get(item.get("row"), str(row))
            row_unit = "%" if item.get("fmt") == "pct" else "₹ crore"
            if name in ("Branches", "ATM", "Employees"):
                row_unit = "number"
        else:
            above = [r for r in heads if r <= row]
            if above:
                block, unit = heads[max(above)].get("name", block), heads[max(above)].get("unit") or ""
            fixed = next((b for rows, b in BLOCKS.items() if row in rows), None)
            block_name = fixed or block or "Order book"
            name, row_unit = item.get("name") or item.get("actual") or "", item.get("unit") or ("" if fixed else unit)
        clients = re.match(r"Clients of \$(\d+) million", item.get("actual") or "")
        if clients:
            block_name, name, row_unit = "Clients", f"USD {clients.group(1)} mn clients", "number"
        elif (item.get("actual") or "").startswith("Headcount"):
            block_name, name, row_unit = "Headcount", "Headcount", "number"
        if not name.strip():
            continue
        quarters = [p for p, v in item.get("q", {}).items() if v is not None]
        years = [p for p, v in item.get("a", {}).items() if v is not None]
        last = max(quarters) if quarters else (max(years) + " (annual)" if years else "")
        yield {"block": block_name, "name": name.strip(), "own": item.get("actual") or "", "note": item.get("note") or "",
               "unit": row_unit.strip("()"), "last": last}


ROUTINE = """## What to do each quarter

1. Find the known parameters first: open the stock's section below, take the document and section title
   listed there, and search the new document for that title. Page numbers move.
2. Then skim the whole investor presentation, and the annual report once a year, for parameters that are
   not listed yet: a new segment, new capacity, a new volume or operating metric. Add the useful ones on a
   new row, with the same generic name as the peers.
3. Check for parameters that the company stopped giving. Keep the row and its history, leave later periods
   blank, and note the quarter in which it stopped. A replacement metric gets its own row.
4. Write each addition and each stop in the stock's change log, with the date.
5. Employees (annual): search the annual report for "employees on roll", "payroll" or "permanent employees"
   (BRSR section, or the directors' report on remuneration). Use the same definition every year and say in
   the scope note if contract workers are included.
"""


def change_log(guide, lines):
    """Dated changes from the guide, plus stopped lines the guide does not mention."""
    log = [list(change) for change in guide.get("changes", [])]
    for line in lines:
        stop = ended(line["note"])
        if stop and not any(kind == "Discontinued" and line["name"] in what for _, kind, _, what in log):
            log.append(["", "Discontinued", stop.split(" from ")[-1], f"{line['block']}: {line['name']} ({stop})"])
    return sorted(log, key=lambda change: change[0], reverse=True)


def ended(note):
    found = re.search(r"(?:not reported|merged into .+?) from FY\d\d(?:Q\d)?", note)
    return found.group(0) if found else ""


def table(header, rows):
    clean = lambda v: str(v).replace("|", "/")
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return out + ["| " + " | ".join(clean(v) for v in r) + " |" for r in rows] + [""]


def comparison(stocks):
    """Generic parameters down, stocks across, each cell the company's own name."""
    cells, order = {}, []
    for ticker, lines in stocks.items():
        for line in lines:
            key = (line["block"], line["name"])
            if key not in cells:
                cells[key] = {}
                order.append(key)
            text = (line["own"] or line["name"]) if line["last"] else (line["note"] or "not reported")
            stop = ended(line["note"])
            if stop and stop not in text:
                text += f" ({stop})"
            cells[key].setdefault(ticker, []).append(text)
    blocks = list(dict.fromkeys(block for block, _ in order))
    order.sort(key=lambda key: blocks.index(key[0]))
    return table(["Block", "Parameter", *stocks],
                 [[b, n, *("; ".join(cells[b, n].get(t, ["not in file"])) for t in stocks)] for b, n in order])


def section(guide, line):
    key = f"{line['block']}/{line['name']}"
    return next((text for match, text in guide.get("where", []) if match in key), "not looked up yet")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("guide", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("data", type=Path, nargs="+")
    args = parser.parse_args()
    specs = {}
    for path in args.data:
        specs.update(json.loads(path.read_text(encoding="utf-8")))
    guides = json.loads(args.guide.read_text(encoding="utf-8"))
    listed = {ticker for group in guides["groups"] for ticker in group["peers"]}
    if set(specs) - listed:
        raise SystemExit(f"Not in a group: {sorted(set(specs) - listed)}")

    out = ["# Source notes for the additional parameters", "",
           "Where each parameter typed into the result Excels comes from. Standard Screener data is not listed.",
           "Industries and peers follow the ConsolidatedView sheet of AnalystVeiwInsight.xlsx.",
           "Page numbers move from quarter to quarter, so search for the section title first.", "",
           "- `not in file`: no value in our Excel. It does not always mean the company does not report it.",
           "- `not reported from ...`: the company stopped giving it. The row and its history stay, later periods are blank.",
           "", *ROUTINE.splitlines(), ""]
    industry = None
    for group in guides["groups"]:
        stocks = {t: list(lines_of(specs[t])) for t in group["peers"] if t in specs}
        if not stocks:
            continue
        if group["industry"] != industry:
            industry = group["industry"]
            out += [f"# {industry}", ""]
        out += [f"## {group['name']}", "", "### Comparison", "", *comparison(stocks)]
        missing = [t for t in group["peers"] if t not in specs]
        if missing:
            out += ["Peers not in these notes yet: " + ", ".join(missing) + ".", ""]
        for ticker, lines in stocks.items():
            guide = guides["stocks"].get(ticker, {})
            out += [f"### {ticker}", ""]
            if guide.get("doc") and not guide.get("url"):
                out.append(f"- Document: {guide['doc']}")
            elif guide.get("url"):
                out.append(f"- Document: [{guide['doc']}]({guide['url']})")
            else:
                out.append("- Document: not looked up yet; values come from the earlier result files.")
            if guide.get("tip"):
                out.append(f"- Tip: {guide['tip']}")
            earlier = [s for s in specs[ticker].get("sources", []) if s.startswith("http") and s != guide.get("url")]
            if earlier:
                out.append("- Other documents used: " + ", ".join(f"[{i}]({u})" for i, u in enumerate(earlier, 1)))
            out.append("")
            out += table(["Block", "Parameter", "Company's name", "Section and page", "Unit", "Scope or derivation", "Last found"],
                         [[l["block"], l["name"], l["own"], section(guide, l), l["unit"], l["note"], l["last"]] for l in lines])
            log = change_log(guide, lines)
            if log:
                out += ["Change log", "", *table(["Noted on", "Type", "From quarter", "What"], log)]
    args.output.write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
