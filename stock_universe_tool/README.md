# stock_universe tool

Writes SQL for `stock_universe` (and every table a ticker change touches). It only **reads** MySQL; you run the
generated `.sql` yourself in MySQL Workbench, on each laptop's database.

Output goes to `C:\MyDocuments\03Business\03DailyData\BonusSplitIPO\scripts\`:
`<yyyymmdd_hhmm>_<what>.sql` + `_report.md` (what changes and why, read this first) + `_changes.csv` (one row per changed field).
Every .sql is wrapped in `START TRANSACTION ... COMMIT`, so you can replace the COMMIT with ROLLBACK for a dry run.

## Commands (run from this folder: `JupyterProjects\stock_universe_tool`)

```
python stock_universe_tool.py --validate cleanup
python stock_universe_tool.py --validate stock JPL HDBFS
python stock_universe_tool.py --validate stock JPL --name "Jio Platforms Ltd" --short "Jio Platforms" --subind 50102010
python stock_universe_tool.py --validate rename ICICIPRULI ICICILIFE
python stock_universe_tool.py check
```

- `cleanup`: every stock in the latest Screener daily file with mcap >= 5,000 Cr or broker coverage
  (AMBIT/MOSL report folders or AnalystVeiwInsight.xlsx ConsolidatedView). Blanks ticker1-4, fixes ticker5/nse/bse/isin,
  names, asset class, bse_industry (Screener "Industry"), subindustry, price, mcap; carries pending ticker changes;
  inserts missing rows (e.g. REITs, which the EOD does not auto-insert; their listing dates go in LISTING_DATES in broker_industry_map.py); syncs portfolio_holdings / wealth_details.
- `stock`: a new IPO or an existing stock. Updates the row the EOD created (or INSERTs one). Options override anything:
  `--name --short --group "<Excel sub-industry title>" --subind <code> --ticker5`.
- `rename OLD NEW`: ticker change. Finds every table with a `ticker` column (information_schema), moves rows to NEW,
  deletes OLD leftovers in derived tables where NEW already has the row, reports clashes in holdings/portfolio tables
  for a manual merge, renames daily_data_s.name (ticker5). `--old5 --new5` if the Screener code differs from the ticker.
  nse_price_history / bse_price_history stay under the old symbol on purpose (ap_process_stock_returns and the
  split_bonus tool join them through ticker_old / ISIN). The report lists research PDFs / KB .txt files and Excel
  files that still use the old ticker (not changed by the tool).
- `--validate`: runs EXPLAIN on each statement (read-only check that tables/columns exist and syntax is right).

## Rules

- **ticker5** = NSE code, else BSE code (Screener -> daily_data_s mapping, Java joins on it).
- **Asset class** (AMFI style): rank by market cap in the latest Screener file; top 100 Large 406010, 101-250 Mid 406020,
  251-500 Small 406030, rest Micro 406040. The report prints the cut-offs used (11-Dec-2026: 1,15,148 / 37,020 / 13,109 Cr).
  AMFI itself uses a 6-month average, so stocks right at a cut-off can differ from AMFI's half-yearly list.
- **Industry** (broker_industry_map.py): `OVERRIDES` (ticker -> code) first; then the broker group (Excel
  ConsolidatedView sub-industry, else the report folder) -> its default code, keeping the current code if it is one of
  the group's allowed codes; uncovered stocks follow covered peers with the same Screener Industry (>= 3 peers, >= 75%).
  New subindustry codes for broker groups are in `NEW_SUBINDUSTRIES` (INSERT ... ON DUPLICATE KEY UPDATE is generated
  when a code is used).
- **Names**: current name is kept unless it is a placeholder (EOD inserts name = ticker) or the company was renamed;
  then the BSE/NSE bhavcopy name is used ("Limited" -> "Ltd" at the end). Exchange names are cut at 25/30 characters, so
  the report flags cut names; fix those with `--name` or `NAME_OVERRIDES`. short_name: kept, else Excel name, else
  name without Ltd.

## Needs

Python with pandas + openpyxl, `db_config.py` in JupyterProjects\DataBaseAccess, the latest
`ScreenerDaily\<date>ScreenerDaily.csv`, and NSE/BSE UDiFF bhavcopies in NseData / BseData.
After a ticker change, also update AnalystVeiwInsight.xlsx, AnalystViewTracker.xlsx, StockMasterFactors.txt,
ResultTracker.xlsx and Config/PropertyFileGenerator.xlsx by hand (listed in the report).
