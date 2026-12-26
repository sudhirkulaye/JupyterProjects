# Program inventory - what to do with each

Python code lives here; the bats that run it live next to the data they work on (not in this repo).
Python for bats: `python` on PATH, or `%USERPROFILE%\anaconda3\python.exe` where Anaconda-only packages are needed.
Database credentials for every program: `DataBaseAccess\db_config.ini` (see `DataBaseAccess\README.md`).

## In use (.py + bat)

| Program | Bats (location) | Notes |
|---|---|---|
| `EODProcess/` upload, EOD procs, index processing, `move_eod_data.py` | `03DailyData\1_UploadDailyData.bat`, `2_RunEODProcs.bat`, `3_ProcessIndexData.bat`, `RunMoveEODData.bat` | logs in `C:\temp\EODProcess`; site admin login asked each run |
| `EmailAutomation/` transaction and month-end performance Gmail drafts | `06ClientData\PMS\1_TransactionEmailDrafts.bat`, `2_PerformanceReportDrafts.bat` | config: `11Property\emailautomation\config.ini`; trades: `06ClientData\PMS\transactions.txt` (saved by the site); `credentials.json`, `token.json` next to the code; none in git |
| `YahooFinance/` consensus download, ticker change / re-fetch | `05ResearchAndAnalysis\...\ResearchReports\YahooConsensus\1_Download_YahooConsensus.bat`, `2_Ticker_Change_or_Refetch.bat` | then Admin > Process Yahoo Consensus on the site (old bats 3, 4 replaced by Java) |
| `DataBaseAccess/db_config.py` | - | shared MySQL connection |
| `report_splitter/` AMBIT Insights + MOSL Morning India dailies -> individual reports filed under FYyyQn\Industry, Sector, MacroEconomy | none: run by Claude (`python run.py plan both`, `apply`, `verify`; README inside) | replaces PdfSplitter + AMBITReport/MOSLReport sheets + MOSLPDFExtractor + QuarterlyReportOrganizer for these brokers; plans, caches, log in `report_splitter\work\` (not in git); never overwrites |
| `split_bonus/` NSE bonus / split events -> idempotent SQL for nse_price_history close, daily_data_s, stock_analyst_reco, stock_split_probability; rescales AnalystViewTracker per-share columns | `03DailyData\BonusSplitIPO\FixBonusSplit.bat` (or say "fix bonus and split" to Claude) | script + report in `BonusSplitIPO\scripts\` for MySQL Workbench (run on each laptop's DB); NSE cache `BonusSplitIPO\nse_corporate_actions.csv`; replaces StockSplits&Bonus.xlsx; README inside |
| `stock_universe_tool/` stock_universe cleanup, new IPO / existing stock, ticker change (every table with a ticker column) -> SQL | none: run by Claude (`python stock_universe_tool.py --validate cleanup | stock <T> | rename OLD NEW | check`; README inside) | only reads MySQL; `.sql` + `_report.md` + `_changes.csv` in `03DailyData\BonusSplitIPO\scripts\` for MySQL Workbench (run on each laptop's DB); industry rules in `broker_industry_map.py` |
| `quant_calls/` monthly quantitative trade / investment calls: consensus + MOSL/AMBIT analysts + technicals + results -> screens, backtests, learning store, call scorecard | none: run by Claude in the monthly review (`python run.py monthly`; README inside) | data in `CoworkProject\ResearchIntelligence\QuantCalls\` (not in git); reads Yahoo CSVs, trackers, Screener workbooks and MySQL, never writes to them; NSE delivery/OI/shareholding downloaded into `QuantCalls\external\` |
| `analyst_reco/` broker report PDFs -> `AnalystViewTracker.xlsx` [AnalystsReco] | none yet: run by Claude (`python run.py extract`, then `python run.py write --run <id> --apply`) | replaces AnalystRecoExtractor + ReportDataExtractConfig2.0 (years read from the report headers); outputs, text cache and overrides in `analyst_reco\work\` (not in git); workbook backed up to `DBInsert\Backup_AnalystViewTracker\` before every write |
| `critical_factors/` Ambit / MOSL critical factors -> `AnalystVeiwInsight.xlsx` (email sheets, ConsolidatedView X, Y, Z, AA, Economy, Sector) | none: run by Claude when asked (`python safe_update.py`, trial by default, `--apply` for real; README inside) | dated backup in `ResearchIntelligence\ExcelBackup\` before the first write of the day; edits the sheet XML, never saves with openpyxl; reads AnalystViewTracker, never writes to it |
| `result_excels/` additional data (JSON) -> copies of the quarterly result Excels, sheets HistoricalData and ModelBFSI; and the same JSON -> `SOURCE_NOTES.md` (`source_notes.py`) | none: run by Claude (`python fill_additional_data.py data.json SOURCE_DIR OUTPUT_DIR`; README inside) | never writes to the source files; copies go to `<quarter>\Claude` for review; edits the sheet XML, never saves with openpyxl |

## Kept for later: port to Java (not a priority)

| Notebook | Where on the site | Note |
|---|---|---|
| AutoSales `AutoSalesCharts.ipynb` | New public page below Sectors in the left menu | Also converts AutoSales.xlsx -> AutoSalesDBInsert.xlsx |
| Other `MaximumDrawdown.ipynb` | `stockanalysis/<TICKER>` | |
| Index&StockReturns `IndexReturns.ipynb` | Index page | Add the graphs the index page does not have yet |
| Index&StockReturns `StockMonthlyReturnsStats.ipynb`, `StockPriceAnalysis.ipynb` | Stock page | Only charts that differ from what the stock page shows |
| Index&StockReturns `StockIndexRelativePerformance.ipynb` | Stock page | Stock vs index return between quarterly result dates (not on stockcompareplus, which has a continuous return vs NIFTY line) |

## Reference only

| Program | Note |
|---|---|
| `TechnicalAnalysis/focus_five_scorer.py` | Focus Five scoring logic (Cowork project, Aug 2026), not run; ideas for a Yahoo consensus ranking. Moved from `CoworkProject\FocusFiveInvestmentIntelligenceSystem` (its notes and outputs stay there) |
| CFAPythonLearning, CFAPythonDataScience&AI | Course notebooks, leave as is |

## Outside this repo

| Location / program | What it does | Status |
|---|---|---|
| `05ResearchAndAnalysis\MutualFunds\MutualFundPortfolioAnalysis\` (`download_mf_portfolios.py`, `mf_analysis.py`) | Windows task `MF_Portfolio_Downloader`, 10th of each month 09:00: downloads PPFAS + HDFC Flexi Cap portfolios, Excel of weight changes / new stocks | To revamp, then move here |
| `03DailyData\DownloadDailyData.ps1`, `ValidateAndSync.ps1` | Daily download + copy to other laptop, used by the scheduled "Download Daily Data" task (`03DailyData\DailyDataTask.md`) | Leave |

## Discarded (2026-12-08; still in git history)

Result-Excel utilities (DB insert script generator, template copier, GenerateTickerExcel, property-file renumbering,
ticker-update check), retirement simulators (now Java), Yahoo weekly dashboard + DB load (now Java),
YahooFinance/Old, PDFSummary (all), Models, ZScore&HMM, ValuationModel, Untitled, ReportLink, NewsExtraction,
database_access.ipynb, FinancialShenanigans, ScreenerExcelsCharts (all), MFPortfolioTrend (Ambit PMS only),
Forward&TTM_PE + TTM_Forward_PE_Price_Return_Volume.py and StockValuationHistory (covered by stockcompareplus),
`reorganize_reports.py` (outside the repo).
