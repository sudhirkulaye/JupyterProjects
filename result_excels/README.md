# result_excels

Fills additional data (segments, geography, capacity, order book and similar) into the quarterly
result Excels `TICKER_FYyyQn.xlsx`, sheets `HistoricalData` and `ModelBFSI` (lenders).

    python fill_additional_data.py data.json SOURCE_DIR OUTPUT_DIR [--only TICKER ...]

- `SOURCE_DIR` is only read. Filled copies go to `OUTPUT_DIR` under the same names, for review.
- Columns are found by period label (FY26, FY27Q2), so the same data works after the columns move.
- Names: C/D generic name (same spelling for all peers), H unit, AJ company's own name, AN scope note.
  The books are printed (B to V), so column widths, print areas and columns E to G stay as they are.
- New cells get the template's input format (blue on yellow). Existing cells keep their format.
- The sheet XML is edited directly, because openpyxl drops the template's form controls.
- With LibreOffice installed (`soffice` on PATH or `--soffice`), stored results of dependent formulas
  are refreshed, because the website reads stored results. Without it, open and save each file in Excel.

A discontinued item keeps its row and history, later periods stay blank and the scope note says
"not reported from FY27Q1" or "merged into <line> from FY27Q1".

    python source_notes.py guide.json SOURCE_NOTES.md data.json [data2.json ...]

Writes the notes on where each parameter is found, by industry with a peer comparison table.

    python parallel_fill.py data.json SOURCE_DIR OUTPUT_DIR [--workers 4]

The same fill, several stocks at a time, each with its own LibreOffice profile.

    python check_lenders.py FILE.xlsx [FILE.xlsx ...]

Checks ModelBFSI: loan mix totals, profit after tax, and years against their quarters.

    python annual_lines.py annual.json SOURCE_DIR data.json --quarter FY27Q2

Turns balance sheet and cash flow figures from annual reports into a data file for the fill script.
Figures already typed in the workbook are kept.

    python check_annual_lines.py FILE.xlsx [FILE.xlsx ...] [--before SOURCE_DIR]

Compares the yearly cash flow, balance sheet and tax with Screener's totals.

Needs `openpyxl` and `lxml`. The data file is not in git; its format is described at the top of the script.
