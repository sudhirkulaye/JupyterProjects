# result_excels

Fills additional data (segments, geography, capacity, order book and similar) into the quarterly
result Excels `TICKER_FYyyQn.xlsx`, sheet `HistoricalData`.

    python fill_additional_data.py data.json SOURCE_DIR OUTPUT_DIR [--only TICKER ...]

- `SOURCE_DIR` is only read. Filled copies go to `OUTPUT_DIR` under the same names, for review.
- Columns are found by period label (FY26, FY27Q2), so the same data works after the columns move.
- Names: C/D generic name (same spelling for all peers), H unit, AJ company's own name, AN scope note.
  The books are printed (B to V), so column widths, print areas and columns E to G stay as they are.
- New cells get the template's input format (blue on yellow). Existing cells keep their format.
- The sheet XML is edited directly, because openpyxl drops the template's form controls.
- With LibreOffice installed (`soffice` on PATH or `--soffice`), stored results of dependent formulas
  are refreshed, because the website reads stored results. Without it, open and save each file in Excel.

Needs `openpyxl` and `lxml`. The data file is not in git; its format is described at the top of the script.
