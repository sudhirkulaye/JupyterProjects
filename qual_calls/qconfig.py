"""Paths and fixed rules for the qualitative calls system.

Code lives here (JupyterProjects\\qual_calls). Every file it writes lives under OUT
(CoworkProject\\ResearchIntelligence\\QualCalls). Sources are only read: AnalystVeiwInsight.xlsx,
AnalystViewTracker.xlsx, ResultTracker.xlsx, the report PDFs, the MySQL database, and the caches that
quant_calls builds (QuantCalls\\data\\*.pkl), which this system reuses instead of rebuilding.

Module is named qconfig (not config) so quant_calls modules, which `import config`, can be imported alongside.
"""
import sys
from pathlib import Path

BIZ = Path(r"C:\MyDocuments\03Business")
INV = BIZ / "05ResearchAndAnalysis" / "StockInvestments"
RI = INV / "CoworkProject" / "ResearchIntelligence"
INSIGHT = RI / "AnalystVeiwInsight.xlsx"
REPORTS = INV / "ResearchReports"
COMPANY_PDF = REPORTS / "CompanyResearchReports"
MACRO_PDF = REPORTS / "MacroEconomy"
SECTOR_PDF = REPORTS / "Sector"
KB_TXT = INV / "CoworkProject" / "KnowledgeBase" / "stocks"
NEWS_WEEKLY = INV / "CoworkProject" / "NewsSummaryAndAnalysis" / "Weekly"   # optional feed from the News project

QUANT_CODE = BIZ / "02workspace" / "JupyterProjects" / "quant_calls"
QUANT_OUT = RI / "QuantCalls"         # moved here from ResearchReports\YahooConsensus on 2026-12-25
QDATA = QUANT_OUT / "data"           # quant caches: prices, consensus, broker_events, result_dates, universe ...

OUT = RI / "QualCalls"
DATA = OUT / "data"                  # own caches (insight rows, snapshots)
ANALYSTS = OUT / "analysts"          # analyst scorecards (by name) + profiles.md
SCREENS = OUT / "screens"            # YYYYMMDD_shortlist.csv, YYYYMMDD_delta.csv
CALLS = OUT / "calls"                # call_log.csv, actions.csv, current_calls.csv, call_scorecard.csv, scorecard_summary.csv
THESES = OUT / "theses"              # one thesis pack per stock: TICKER.md (living document)
THESIS_LOG = OUT / "thesis_log"      # TICKER.md, dated entries, newest on top
MEMOS = OUT / "memos"                # YYYYMM_memo.md (monthly), YYYYMMDD_flash.md (results-day)
LEARN = OUT / "learning"             # notes.md, knowledge.json
STATE = OUT / "state.json"           # last run dates (for delta runs) and build progress

for _d in (DATA, ANALYSTS, SCREENS, CALLS, THESES, THESIS_LOG, MEMOS, LEARN):
    _d.mkdir(parents=True, exist_ok=True)

TARGET_BROKERS = ("MOSL", "AMBIT")

# Rules (agreed with Sudhir 2026-12-20)
# TRADE: yardstick +-12 % within 40 trading days, 6 % stop (for scoring); Claude may exit earlier with a reason.
# INVEST: success +25 % within 15 months (ideal 12). No price stop: a fall of 15 % from entry triggers a written
#         thesis REVIEW (usually ACCUMULATE if the thesis holds). FAIL = thesis broken, or 15 months with no target.
TRADE = dict(target=0.12, stop=0.06, max_days=40)
INVEST = dict(target=0.25, review=0.15, max_days=315)
INVEST_IDEAL_DAYS = 250


def use_quant():
    """Make quant_calls modules importable (prices, brokers, results ...)."""
    p = str(QUANT_CODE)
    if p not in sys.path:
        sys.path.insert(0, p)
