"""Paths and constants for the analyst report extraction pipeline."""
from pathlib import Path

STOCK_DIR = Path(r"C:\MyDocuments\03Business\05ResearchAndAnalysis\StockInvestments")
REPORTS_DIR = STOCK_DIR / "ResearchReports" / "CompanyResearchReports"
TRACKER_XLSX = STOCK_DIR / "QuarterResultsScreenerExcels" / "DBInsert" / "AnalystViewTracker.xlsx"
RECO_SHEET = "AnalystsReco"
BACKUP_DIR = TRACKER_XLSX.parent / "Backup_AnalystViewTracker"

HERE = Path(__file__).resolve().parent
WORK_DIR = HERE / "work"                  # not in git: text cache, ledger, run outputs
TEXT_CACHE = WORK_DIR / "text_cache"
LEDGER_DB = WORK_DIR / "ledger.sqlite"
RUNS_DIR = WORK_DIR / "runs"

QUARTERS = ["FY26Q4", "FY27Q1", "FY27Q2"]   # folders in scope
BROKERS = ["AMBIT", "MOSL", "PL", "AXIS"]
