"""What to save, what to skip, and how report names map to folders. Edit here when Sudhir decides a new case."""
import re

# Report headings never saved (matched case-insensitively against the TOC heading / title / MOSL link name).
EXCLUDE = {
    "AMBIT": [r"ten interesting things", r"10 interesting things", r"channel checks?", r"whatsupp"],
    "MOSL": [r"-CO-PG", r"corner office", r"experts? speak"],   # Corner Office (15 Dec), Expert Speak (16 Dec): not saved
}

# Headings that are not sure either way: planned as "ask" so Claude confirms with Sudhir first.
ASK = {
    "AMBIT": [],
    "MOSL": [r"thematic"],
}

# Macro / strategy reports -> MacroEconomy\YYYYMMDD_<Name>_BROKER.pdf. First match wins.
MACRO = [
    # MOSL recurring reports saved outside MacroEconomy (folders in MACRO_DIR_OVERRIDE). Before "strategy".
    (r"fund(\s|%20|[-_&]|%26)*folio", "FundFolio"),                                  # monthly MF tracker
    (r"bulls?(\s|%20|[-_&]|%26)*bears?", "Bulls&BearsValuationsHandbook"),           # monthly valuations handbook
    (r"strategy(\s|%20|[-_&]|%26)*voices?|^voices?\b", "VOICE"),                     # quarterly management-commentary compendium
    (r"management(\s|%20|[-_&]|%26)*says", "MANAGEMENT_SAYS"),
    (r"wealth(\s|%20|[-_&]|%26)*creation", "WealthCreation"),                        # annual wealth creation study
    (r"alpha(\s|%20|[-_&]|%26)*strategist", "AlphaStrategist"),
    (r"coffee(\s|%20|[-_])*can", "CoffeeCanPortfolio"),            # AMBIT annual Coffee Can Portfolio
    (r"derivative", "DerivativeInsights"),
    (r"activity tracker", "ActivityTracker"),
    (r"earnings tracker", "Strategy"),
    (r"flipbook", "Strategy"),
    (r"quant", "QuantResearch"),
    (r"^strategy|india[_ ]strategy|^strategy-", "Strategy"),
    (r"eagle[- ]eye", "Strategy"),
    (r"ecoscope|^eco([-_ ]|$)", "EcoScope"),
    (r"^economy|macro[- ]?cap", "Economy"),
    (r"strategy", "Strategy"),
]

OTHER_MOSL = r"C:\MyDocuments\03Business\05ResearchAndAnalysis\StockInvestments\ResearchReports\OtherReports\MOSL"

# Macro names taken from the report title even when the heading is a generic one such as "Strategy".
TITLE_NAMES = {"CoffeeCanPortfolio"}

# Macro names saved outside MacroEconomy (same YYYYMMDD_<Name>_BROKER[_n].pdf naming).
MACRO_DIR_OVERRIDE = {
    "FundFolio": r"C:\MyDocuments\03Business\05ResearchAndAnalysis\MutualFunds\MOSLFundFolio",
    "Bulls&BearsValuationsHandbook": OTHER_MOSL + r"\Bulls&Bear",
    "VOICE": OTHER_MOSL + r"\VOICE",
    "MANAGEMENT_SAYS": OTHER_MOSL + r"\ManagementSays",
    "WealthCreation": OTHER_MOSL + r"\WealthCreation",
    "AlphaStrategist": OTHER_MOSL + r"\Other",
}

# AMBIT TOC heading or MOSL link name -> report name used in the file name (before the sector folder lookup).
SECTOR_NAME = {
    "auto ancs": "Autoancillaries", "auto ancillaries": "Autoancillaries",
    "metals & mining": "Metals", "metals and mining": "Metals",
    "utilities": "Utilities", "life insurance": "LifeInsurance", "life-insurance": "LifeInsurance",
    "infrastructure construction": "InfrastructureConstruction",
    "travel_ leisure": "Travel&Tourism", "travel_%20leisure": "Travel&Tourism", "travel & leisure": "Travel&Tourism",
    "healthcare_bpo": "HealthCare", "healthcare-bpo": "HealthCare",
    "banks-credit": "Banks", "banks-interest": "Banks", "financials_bank": "Banks",
    "financial-gen-insurance": "GeneralInsurance", "cables_wires": "Cables&Wires",
    "it": "Technology", "pharma_monthly": "Healthcare", "financial-amc": "AMC", "financial-banks": "Banks", "technology-acn": "Technology",
}

# Sector folders for names the FolderStructure sheet does not list (sheet wins when it has the name).
SECTOR_FOLDER_EXTRA = {
    "Cables&Wires": "Industrials", "Fintech": "BFSI", "Banks": "BFSI", "GeneralInsurance": "Insurance",
    "InfrastructureConstruction": "Infra", "Automobiles": "Auto", "Autoancillaries": "Auto",
}

RATING = r"(BUY|SELL|HOLD|ADD|REDUCE|NEUTRAL|NOT RATED|NR|UNDER REVIEW|UR)"

# MOSL link types that are single-company reports.
MOSL_COMPANY_TYPES = {"RU", "CU", "IC", "CO", "AR", "ARA", "AM"}


def match_any(patterns, text):
    return any(re.search(p, text, re.I) for p in patterns)


def macro_name(text):
    for pat, name in MACRO:
        if re.search(pat, text, re.I):
            return name
    return None


# Acronyms kept in capitals in file names (Sudhir, 23 Dec 2026: "EMS_MOSL", not "Ems_MOSL").
ACRONYMS = {"EMS", "IT", "ITES", "AMC", "AMCS", "NBFC", "NBFCS", "HFC", "MFI", "BFSI", "FMCG", "QSR", "EV", "EVS", "PSU", "PSUS",
            "CDMO", "CRDMO", "API", "OMC", "OMCS", "CGD", "IPO", "REIT", "REITS", "ESG", "MF", "GST", "RBI", "MPC", "CPC", "US",
            "AI", "SME", "MSME", "PV", "CV", "2W", "EPC", "BESS", "GCC", "GCCS", "ERD", "DMF", "FPI", "FII", "DII", "MTF", "SIP",
            "UPI", "PLI", "DCR", "ALMM", "IPP", "T&D", "LNG", "CNG", "PE", "VC", "GDP", "CPI", "WPI", "FY", "Q1", "Q2", "Q3", "Q4"}


def compact(name):
    """'Oil & Gas' -> 'Oil&Gas', 'Consumer Durables' -> 'ConsumerDurables' (Sudhir's sector file style)."""
    name = re.sub(r"\s*\b(chartbook|sector update)\b\s*", " ", name, flags=re.I).strip()
    key = name.lower()
    if key in SECTOR_NAME:
        return SECTOR_NAME[key]
    name = re.sub(r"\b(chartbook|sector update|monthly|thematic)\b", "", name, flags=re.I)
    name = name.replace("%20", " ").replace("_", " ").replace("-", " ")
    parts = [p for p in re.split(r"\s+", name.strip()) if p]
    out = "".join(p if p == "&" else p.upper() if p.upper() in ACRONYMS
                  else (p[0].upper() + p[1:] if p.isupper() is False else p.capitalize()) for p in parts)
    return out.replace(" ", "")
