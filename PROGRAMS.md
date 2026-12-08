# Program inventory - what to do with each

Python code lives here; the bats that run it live next to the data they work on (not in this repo).
Python for bats: `python` on PATH, or `%USERPROFILE%\anaconda3\python.exe` where Anaconda-only packages are needed.
Database credentials for every program: `DataBaseAccess\db_config.ini` (see `DataBaseAccess\README.md`).

## In use (.py + bat)

| Program | Bats (location) | Notes |
|---|---|---|
| `EODProcess/` upload, EOD procs, index processing, `move_eod_data.py` | `03DailyData\1_UploadDailyData.bat`, `2_RunEODProcs.bat`, `3_ProcessIndexData.bat`, `RunMoveEODData.bat` | logs in `C:\temp\EODProcess` |
| `EmailAutomation/` transaction and month-end performance Gmail drafts | `06ClientData\PMS\1_TransactionEmailDrafts.bat`, `2_PerformanceReportDrafts.bat` | `config.ini`, `credentials.json`, `token.json`, `transactions.txt` next to the code, not in git |
| `YahooFinance/` consensus download, ticker change / re-fetch | `05ResearchAndAnalysis\...\ResearchReports\YahooConsensus\1_Download_YahooConsensus.bat`, `2_Ticker_Change_or_Refetch.bat` | then Admin > Process Yahoo Consensus on the site (old bats 3, 4 replaced by Java) |
| `DataBaseAccess/db_config.py` | - | shared MySQL connection |

## To decide

| Folder / program | What it does | Suggested | Decision |
|---|---|---|---|
| AutoSales `AutoSalesCharts.ipynb` | AutoSales.xlsx -> AutoSalesDBInsert.xlsx + charts | Keep .py + bat (data prep); charts -> Java later? | |
| Other `FinancialShenanigans.ipynb` | DB checks for accounting red flags | Keep .py or Java | |
| Other `MaximumDrawdown.ipynb` | Drawdown charts | Java has drawdowns (home, MF types) -> Discard? | |
| Index&StockReturns `IndexReturns.ipynb` | Index return stats/charts | Java has index stats pages -> Discard? | |
| Index&StockReturns `StockMonthlyReturnsStats.ipynb`, `StockPriceAnalysis.ipynb` | Stock return stats / price charts | Java (stock page) or Discard | |
| Index&StockReturns `Forward&TTM_PE.ipynb`, `TTM_Forward_PE_Price_Return_Volume.py` | TTM / forward PE vs price | Java (stock page) or Discard | |
| Index&StockReturns `StockIndexRelativePerformance.ipynb` | Stock vs index, writes Excel (to old user folder) | Keep .py + bat or Java | |
| ScreenerExcelsCharts `ChartForSheet&Row.ipynb` | Charts from result Excels, driven by the website's property file | Java or Keep .py + bat | |
| ScreenerExcelsCharts `CompareResultData`, `CompareSegmentDataForTechnology`, `CompareLoanSegmentForLarge/MidCapBanks`, `StockAnalysis`, `AnalystRecoHistory` | Comparison / history charts from Excels | Java (stock compare/analysis exist) or Discard | |
| StockValuation `StockValuationHistory.ipynb` | PE/valuation history chart from Excel | Java or Discard | |
| MFPortfolioTrend `PPFFPortfoloStocks.ipynb` | PMS holdings trend charts (Ambit Coffee Can) | Decide with the MF portfolio revamp below | |
| PDFSummary `IntelligentReportSummarizer.ipynb` | Llama summary of research PDFs | Decide | |
| CFAPythonLearning, CFAPythonDataScience&AI | Course notebooks | Leave as is (not required) | Leave |

## Outside this repo

| Location / program | What it does | Status |
|---|---|---|
| `05ResearchAndAnalysis\MutualFunds\MutualFundPortfolioAnalysis\` (`download_mf_portfolios.py`, `mf_analysis.py`) | Windows task `MF_Portfolio_Downloader`, 10th of each month 09:00: downloads PPFAS + HDFC Flexi Cap portfolios, Excel of weight changes / new stocks | To revamp, then move here |
| `...\CoworkProject\FocusFiveInvestmentIntelligenceSystem\focus_five_scorer.py` | Cowork project: scores stocks from Yahoo consensus + broker views + qualitative scores, suggests actions (last run Aug 2026) | Decide |
| `03DailyData\DownloadDailyData.ps1`, `ValidateAndSync.ps1` | Scheduled daily download + copy to other laptop | Leave |
| `...\CompanyResearchReports\reorganize_reports.py` | One-off PDF folder reorganise | Discard |

## Discarded (2026-12-08; still in git history)

Result-Excel utilities (DB insert script generator, template copier, GenerateTickerExcel, property-file renumbering,
ticker-update check), retirement simulators (now Java), Yahoo weekly dashboard + DB load (now Java),
YahooFinance/Old, PDFSummary/Old, Models, ZScore&HMM, ValuationModel, Untitled, ReportLink, NewsExtraction,
database_access.ipynb.
