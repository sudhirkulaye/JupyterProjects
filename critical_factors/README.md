# critical_factors

Keeps `AnalystVeiwInsight.xlsx` up to date from the Ambit Insights and MOSL Morning India critical factors (CFs).
Run by Claude, only when Sudhir asks. Rules: the instruction and handover files in `CoworkProject\ResearchIntelligence`.

| File | What |
|---|---|
| `safe_update.py` | The one command for every change. Trial by default; `--apply` changes the workbook |
| `cf_tools.py` | Add CF rows, suggest tickers, add a stock to ConsolidatedView, correct a ticker, audit |
| `aview.py` | List pending rows, show rows, edit ConsolidatedView X, Y, Z, AA, Economy and Sector, fix colours, check |
| `refresh_reco.py`, `exceptions.json` | Rebuild columns Z and AA from `AnalystViewTracker.xlsx` (read only) |

## Usual commands

```
python cf_tools.py audit <workbook>
python safe_update.py --append mosl <day's .md file> "?"                         suggestions only
python safe_update.py --append mosl <day's .md file> "Banks,EMS,POLYMED"         trial
python safe_update.py --append mosl <day's .md file> "Banks,EMS,POLYMED" --apply
python safe_update.py --retext mosl <day's .md file>                             correct rows already added (trial)
python aview.py pending <workbook>
python safe_update.py --edits edits.json --reco --apply
```

`--apply` stops if Excel has the workbook open, makes a dated backup in `ExcelBackup` on the first update of the day (`--backup` for an extra one), checks the result, and replaces the
workbook only if nobody saved it in the meantime.

## Rules

- Claude chooses every ticker; the program only suggests.
- In edits, name ConsolidatedView cells by ticker or title: `"X:AUBANK"`, `"Y:METALS - STEEL"`. Rows move.
- Story colour in X and Y, set from the opening words: positive or leaning positive green, negative or leaning negative red, plain Neutral or Mixed black.
- Inside a green story the "However" part is red; inside a red story it is green. A neutral story has a red "However" part, or, with `{neg-first}` at the start, a red opening and a green "However" part.
- "The key debate is ..." is always red and bold. `**phrase**` makes a key phrase bold (never a whole sentence). `[[sentence]]` forces red, `{{sentence}}` forces green.
- Economy and Sector cells take the same marks. A sector story starts with `{story:green}`, `{story:red}`, `{story:black}` or `{story:neg-first}`. `{like:F14}` at the start copies the format of that cell first (for example when a trend changes from Weakening to Mixed).
- Coloured text is stored in `xl/sharedStrings.xml`, as Excel does. The website reader (POI 3.15) splits coloured text stored inside a sheet (inlineStr) into several cells and shifts the columns, so never store it that way. `check` fails if it finds any.
- Never save the workbook with openpyxl or pandas. Never overwrite or delete a backup.

Changes from the handover code: colour and bold rules, cells named by ticker, `exceptions.json` read as UTF-8, and line
breaks saved by Excel no longer counted as changes in Z and AA.
