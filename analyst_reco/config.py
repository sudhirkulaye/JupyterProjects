"""Paths and constants for the analyst report extraction pipeline."""
import os
from pathlib import Path

STOCK_DIR = Path(r"C:\MyDocuments\03Business\05ResearchAndAnalysis\StockInvestments")
REPORTS_DIR = STOCK_DIR / "ResearchReports" / "CompanyResearchReports"
TRACKER_XLSX = STOCK_DIR / "QuarterResultsScreenerExcels" / "DBInsert" / "AnalystViewTracker.xlsx"
if os.environ.get("ANALYST_TRACKER"):     # test runs: point the pipeline at a copy of the workbook
    TRACKER_XLSX = Path(os.environ["ANALYST_TRACKER"])
RECO_SHEET = "AnalystsReco"
BACKUP_DIR = TRACKER_XLSX.parent / "Backup_AnalystViewTracker"

HERE = Path(__file__).resolve().parent
WORK_DIR = HERE / "work"                  # not in git: text cache, ledger, run outputs
TEXT_CACHE = WORK_DIR / "text_cache"
LEDGER_DB = WORK_DIR / "ledger.sqlite"
RUNS_DIR = WORK_DIR / "runs"

def latest_quarters(n=3):
    """The n latest FYyyQn folders: the sheet tracks the last few quarters only."""
    import re
    qs = sorted(p.name for p in REPORTS_DIR.iterdir() if p.is_dir() and re.fullmatch(r"FY\d{2}Q[1-4]", p.name))
    return qs[-n:]


QUARTERS = latest_quarters()                  # folders in scope (FY26Q4, FY27Q1, FY27Q2 in Dec 2026)
BROKERS = ["AMBIT", "MOSL", "PL", "AXIS"]
