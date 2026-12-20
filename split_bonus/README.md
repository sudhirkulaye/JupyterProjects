# split_bonus: fix bonus and split

Replaces the manual routine (query `stock_split_probability` in `stock_split_bonus.sql`, look the stock up on NSE,
work out the ratio, fill `StockSplits&Bonus.xlsx`, copy the generated UPDATEs). Say "fix bonus and split" to Claude,
or double-click `C:\MyDocuments\03Business\03DailyData\BonusSplitIPO\FixBonusSplit.bat`.

## What one run does

1. Downloads NSE corporate actions (main board and SME) from nseindia.com: bonus, face-value split and
   consolidation, plus demerger / rights for the report. Kept in `BonusSplitIPO\nse_corporate_actions.csv`
   (all of 2021 onwards the first time, then the last 120 days each run).
2. Checks every event of the last 120 days (`--since` for longer) against **this laptop's** MySQL, read-only:
   is `nse_price_history.close_price` before the ex-date already on the new share basis? Are `daily_data_s.cmp`
   and `stock_analyst_reco.cmp/target` rows still on the old basis? Is the `stock_split_probability` row there and
   marked YES? It also lists drops in `stock_split_probability` that NSE does not explain (demerger, ETF, real fall).
3. Writes `BonusSplitIPO\scripts\<yyyymmdd_hhmm>_split_bonus.sql` and `_report.txt`.
4. Lists the `AnalystViewTracker.xlsx` rows (AnalystsReco, AnalystsRecoNew) whose price / target / EPS are on the
   old basis; `--excel-apply` rescales them (backup in `DBInsert\Backup_AnalystViewTracker\` first).
5. Lists the Yahoo `WeeklyConsensus` CSV rows (weekly files + YahooConsensusHistory.csv) on the old basis;
   `--yahoo-apply` rescales TP, EPS, Year Ago EPS and Current Price (changed files copied to `YahooConsensus\Old\` first).
6. Renamed stocks (stock_universe.ticker_old, e.g. AKZOINDIA -> JSWDULUX): the history under the old symbol is
   scaled too, guarded by the gap at the rename (it moves only while it is exactly 1/m away from the new symbol).

## Why running anything twice is harmless

- **SQL.** `nse_price_history.previous_close_price` is never adjusted, so the script measures, per event, the
  multiplier already applied to the close before the ex-date (`@a`). The UPDATE runs only while `@a` is 1 (old
  basis); after it runs `@a` equals the ratio and the next run skips it. `daily_data_s` and `stock_analyst_reco`
  rows are scaled one by one only while their price sits at the old-basis level next to the NSE close of that day
  (a row with a wrong price far from both levels is left alone). Tested: the second and third runs change 0 rows.
  The same script can be run on the other laptop's database: it fixes only what is still on the old basis there.
- **Excel.** Each row's `Adj. Factor` column (far right) holds the multiplier already applied. A row is changed by
  (multiplier it should carry) / (multiplier it carries), so a second run, or a run on the other laptop's copy,
  changes nothing. A row whose price fits neither basis is listed for review, not changed.
  `analyst_reco run.py fix` compares PDF numbers on the same basis (it multiplies them by `Adj. Factor`).
- **WeeklyConsensus.** Each row's `Current Price` shows its basis (next to the raw NSE close of its date, or that
  close times the multiplier), so only old-basis rows are scaled; a second run finds none. Admin > Process Yahoo
  Consensus still works: its own rescaling only acts where it finds the split's TP/EPS jump, which is gone.

Not changed (listed in the report when relevant): open/high/low prices (as before), `portfolio_holdings` /
`wealth_details` quantity and rate, `stock_valuation`, `stock_pnl`, BSE-only stocks.

## Commands

```
python run.py                    check + SQL script + Excel dry run
python run.py --excel-apply      also rescale AnalystViewTracker.xlsx (Excel must be closed)
python run.py --yahoo-apply      also rescale the WeeklyConsensus CSVs
python run.py --since 2016-01-01 check older events (an audit; nse_price_history starts 2015-11-27)
python run.py --no-fetch         use the cached NSE events
python run.py --full-history     re-download NSE events from 2021
```

## Both laptops (HPSpectre, REDMIBOOK15)

Each laptop has its own MySQL, so the SQL has to be run on both. Either run the bat on each laptop and run its
script there, or run the same script in Workbench on both (it only fixes what is still on the old basis).
The code (`JupyterProjects`), the bat and the NSE cache (`03DailyData\BonusSplitIPO`) travel with FileCopier;
`AnalystViewTracker.xlsx` and WeeklyConsensus too, so (Sudhir, 2026-12-12) rescale them on HPSpectre only and
copy them to the Redmi; on the Redmi only generate and run the SQL.
Needs Python with `pymysql`, `requests`, `openpyxl` (same as EODProcess) and `DataBaseAccess\db_config.ini`.
Paths are the same on both laptops; to change one, create `split_bonus.ini` here (see `config.py`).

## Open / high / low / volume (from 2026-12-20)

New events: the script scales close, open, high, low and last price by the ratio and traded quantity by its inverse,
in one guarded statement (`previous_close_price` and traded value stay as traded: they tell adjusted rows from raw ones).

`python ohlc_catchup.py` (one-time, already generated as `20261220_1043_ohlc_catchup.sql`): open/high/low/last for
past events where only close was adjusted. Each row's factor is close / next day's previous close; a row is scaled
only while its low sits far above its close (after a split) and the scaled row brackets its close, so a rerun changes
nothing. Run it after the split_bonus scripts on each laptop. Traded quantity of past rows is not changed.
