"""Paths for the daily broker report splitter (AMBIT Insights, MOSL Morning India)."""
from pathlib import Path

STOCK_DIR = Path(r"C:\MyDocuments\03Business\05ResearchAndAnalysis\StockInvestments")
REPORTS = STOCK_DIR / "ResearchReports"
COMPANY_DIR = REPORTS / "CompanyResearchReports"          # FYyyQn\<Industry>\FYyyQn_TICKER_BROKER[_n].pdf
SECTOR_DIR = REPORTS / "Sector"                           # <Sector>\YYYYMMDD_Name_BROKER[_n].pdf
MACRO_DIR = REPORTS / "MacroEconomy"                      # YYYYMMDD_Name_BROKER[_n].pdf
AMBIT_DAILY = COMPANY_DIR / "AMBITDaily"                  # "Ambit Insights_10Dec2026.pdf", "Ambit Results Insights_25Nov2026.pdf"
MOSL_DAILY = COMPANY_DIR / "MOSLMorningIndia"             # "MORNING_INDIA-20261210-MOFSL-MI-PG020.pdf"
PROPERTY_XLSX = STOCK_DIR / "QuarterResultsScreenerExcels" / "DBInsert" / "PropertyFileGenerator.xlsx"
HERE_ROOT = Path(__file__).resolve().parent.parent
# Sudhir's stock classification: ConsolidatedView col B (broker group) of this workbook, and the
# group <-> report-folder map kept by stock_universe_tool. A company report goes to its group's folder.
INSIGHT_XLSX = STOCK_DIR / "CoworkProject" / "ResearchIntelligence" / "AnalystVeiwInsight.xlsx"
GROUP_MAP_DIR = HERE_ROOT / "stock_universe_tool"                 # sibling folder in JupyterProjects (moved 15 Dec 2026)
DOWNLOADS = Path.home() / "Downloads"                     # where Chrome saves AMBIT full reports

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"                                      # not in git: plans, caches, log
PLANS = WORK / "plans"
UNIVERSE_CSV = WORK / "stock_universe.csv"                # cache of the DB table stock_universe
ALIASES_JSON = WORK / "aliases.json"                      # broker code (Bloomberg) -> NSE ticker, learnt from saved PDFs
SECTOR_MAP_JSON = WORK / "sector_map.json"                # FolderStructure sheet: report name -> Sector subfolder
LOG_CSV = WORK / "log.csv"

QUARTER_LOOKBACK = 8                                      # quarters searched for a ticker's industry folder
SEASON_SHARE = 0.5                                        # new quarter folder = season once it covers 50% of the previous one
