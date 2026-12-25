"""Paths and fixed rules for the quantitative calls system.

Code lives here (JupyterProjects\\quant_calls, in git). Every data file it writes lives under
OUT (CoworkProject\\ResearchIntelligence\\QuantCalls, next to QualCalls), never in the code folder. Source files are only read:
YahooConsensusHistory.csv, WeeklyConsensus\\*.csv, AnalystViewTracker.xlsx, ResultTracker.xlsx,
the Screener workbooks and the MySQL database are never modified.
"""
from pathlib import Path

BIZ = Path(r"C:\MyDocuments\03Business")
INV = BIZ / "05ResearchAndAnalysis" / "StockInvestments"
YC = INV / "ResearchReports" / "YahooConsensus"
WEEKLY = YC / "WeeklyConsensus"
QR = INV / "QuarterResultsScreenerExcels"
DBINSERT = QR / "DBInsert"
TRACKER = DBINSERT / "AnalystViewTracker.xlsx"
RESULT_TRACKER = DBINSERT / "ResultTracker.xlsx"
INDEX_DIR = BIZ / "03DailyData" / "IndexData"
HOLIDAYS = BIZ / "02workspace" / "JupyterProjects" / "EODProcess" / "NseBseHolidays.txt"

RI = INV / "CoworkProject" / "ResearchIntelligence"   # QualCalls and QuantCalls side by side
OUT = RI / "QuantCalls"
DATA = OUT / "data"            # cleaned, rebuilt caches (safe to delete; `run.py prepare` rebuilds)
EXTERNAL = OUT / "external"    # internet downloads (kept; only new days are fetched)
LEARN = OUT / "learning"       # the evolving knowledge: weights, analyst scores, notes
BACKTEST = OUT / "backtest"
CALLS = OUT / "calls"          # current_calls.csv, call_scorecard.csv, scorecard_summary.csv
MEMOS = OUT / "memos"

for _d in (DATA, EXTERNAL, LEARN, BACKTEST, CALLS, MEMOS):
    _d.mkdir(parents=True, exist_ok=True)

PRICE_START = "2023-01-01"     # enough for 200-DMA and 52-week levels before the first consensus week

# Success rules (agreed with Sudhir 2026-12-20)
TRADE = dict(target=0.12, stop=0.06, max_days=40)          # trading days
INVEST = dict(target=0.25, stop=0.15, max_days=315)         # ~15 months of trading days; ideal 12 months (~250)
INVEST_IDEAL_DAYS = 250

TARGET_BROKERS = ("MOSL", "AMBIT")   # the brokers Sudhir asked to weigh; others are kept as context
