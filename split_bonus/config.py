"""Paths and settings for the split / bonus fixer.

Both laptops (HPSpectre, REDMIBOOK15) keep the same C:\\MyDocuments layout, so the defaults below work on
both. To change anything on one laptop only, put it in split_bonus.ini next to this file (not in git):

    [paths]
    scripts_dir = D:\\somewhere\\scripts
    [settings]
    lookback_days = 120

Database login: the shared ..\\DataBaseAccess\\db_config.ini (each laptop has its own copy and its own MySQL).
"""
import configparser
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "DataBaseAccess"))

_cfg = configparser.ConfigParser(interpolation=None)
_cfg.read(HERE / "split_bonus.ini")


def _path(key, default):
    return Path(_cfg.get("paths", key, fallback=default))


BONUS_DIR = _path("bonus_dir", r"C:\MyDocuments\03Business\03DailyData\BonusSplitIPO")
SCRIPTS_DIR = _path("scripts_dir", str(BONUS_DIR / "scripts"))          # generated .sql + report
EVENTS_CSV = _path("events_csv", str(BONUS_DIR / "nse_corporate_actions.csv"))  # NSE bonus/split cache (synced)
TRACKER_XLSX = _path("tracker_xlsx", r"C:\MyDocuments\03Business\05ResearchAndAnalysis\StockInvestments"
                                     r"\QuarterResultsScreenerExcels\DBInsert\AnalystViewTracker.xlsx")
TRACKER_BACKUP_DIR = _path("tracker_backup_dir", str(TRACKER_XLSX.parent / "Backup_AnalystViewTracker"))

LOOKBACK_DAYS = _cfg.getint("settings", "lookback_days", fallback=120)    # NSE events re-checked every run
HISTORY_START = "2021-01-01"   # NSE events cached from here (AnalystsRecoNew rows start in Jan 2021)

# Sheets of AnalystViewTracker.xlsx with per-share numbers: sheet -> (date header, per-share headers)
TRACKER_SHEETS = {
    "AnalystsReco": ("Date", ["Price", "Target", "EPS Y0", "EPS Y1", "EPS Y2", "EPS Y3"]),
    "AnalystsRecoNew": ("Date", ["Price", "TP", "EPS"]),
}
ADJ_HEADER = "Adj. Factor"     # cumulative split/bonus multiplier already applied to the row (blank = 1)
