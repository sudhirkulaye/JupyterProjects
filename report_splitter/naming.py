"""Content-based names for Sector and MacroEconomy reports (one-time rename 23 Dec 2026, same rules for new reports).

Sector:  Sector\\<Group>\\YYYYMMDD_<SubSector>_BROKER[_n].pdf  -- Group = Sectors-page group of sudhirkulaye's site
         (AnalystVeiwInsight.xlsx [Sector]), the same group names as the company folders; plus Thematic (Accounting, ESG).
Macro:   MacroEconomy\\YYYYMMDD_<Series><Topic>_BROKER[_n].pdf -- Series = recurring publication (EcoScope, MacroCap,
         EagleEye, StrategyFlipbook, MFActivityTracker, WeeklyDerivatives, ResultsPreview...), Topic = data release
         (CPI, GDP, GST, RBIPolicy...) where there is one.
"""
import re

STRIP = [r"Investors are advised to refer through important disclosures made at the (?:last|end) page of the Research Report\.?",
         r"Motilal Oswal research is available on .{0,160}?(?:Capital(?: IQ)?\.?|Factset)",
         r"Ambit Capital and\s*/\s*or its affiliates do and seek to do business.{0,700}?investment decisions?\.",
         r"Please refer to the Disclaimers and Disclosures at the end of this Report\.?",
         r"(?:UPDATE|NEW RELEASE)?Private Circulation Only\..{0,300}?Securities A ?ct of 1933\.?"]



def body(x, n=1500):
    t = " ".join(x["p"])
    t = re.sub(r"\S+@\S+", "", t)
    t = " ".join(t.split())
    for p in STRIP:
        t = re.sub(p, " ", t, flags=re.I)
    return " ".join(t.split())[:n]


MARK = {"KOTAK": r"Kotak Institutional Equities|Sanjeev Prasad|Suvodeep Rakshit|Private Circulation Only", "MOSL": r"Motilal Oswal|MOFSL",
        "AMBIT": r"Ambit Capital"}


def real_broker(x, b, own=None):
    t = " ".join(x["p"])[:3000]
    if own in MARK and re.search(MARK[own], t): return own
    if re.search(r"Kotak Institutional Equities|Sanjeev Prasad|Suvodeep Rakshit", t): return "KOTAK"
    if re.search(r"Motilal Oswal|MOFSL", t): return "MOSL"
    if re.search(r"Ambit Capital", t): return "AMBIT"
    return None


TOPICS = [  # (regex, token) checked on the report title area; earliest match wins
    (r"\bGST\b", "GST"), (r"\bCPI\b|retail inflation|consumer price", "CPI"), (r"\bWPI\b|wholesale (price|inflation)", "WPI"),
    (r"\bIIP\b|industrial (output|production)", "IIP"), (r"\bGDP\b|\bGVA\b", "GDP"),
    (r"\bMPC\b|monetary policy|policy review|repo rate|rate (cut|hike)", "RBIPolicy"),
    (r"union budget|interim budget|\bbudget\b", "Budget"), (r"fiscal|government finances|\bCGA\b|state finances", "Fiscal"),
    (r"\bBoP\b|balance of payments|current account|\bCAD\b", "BoP"),
    (r"merchandise|trade (deficit|data|balance)|exports|imports", "Trade"),
    (r"\bEAI\b|economic activity index", "EAI"), (r"\bPMI\b", "PMI"),
    (r"bank credit|credit growth|deposit growth|money supply", "Credit"), (r"liquidity", "Liquidity"),
    (r"pay commission|\bCPC\b", "PayCommission"), (r"rupee|\bINR\b|FX reserves|forex", "Rupee"),
    (r"employment|labour|jobs|\bPLFS\b", "Jobs"), (r"tariff|trade deal|\bFTA\b", "TradeDeal"),
]


def topic(title):
    best = None
    for pat, tok in TOPICS:
        m = re.search(pat, title, re.I)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), tok)
    return best[1] if best else ""


def macro_series(x):
    """x: dict(name=old file name or YYYYMMDD_<Name>_BROKER.pdf, p=[page texts], pages=int) -> (broker, series)."""
    name, b, pages = x["name"], body(x), x["pages"]
    broker = re.search(r"_([A-Z]+)(?:_\d+)?\.pdf$", name).group(1)
    broker = {"AAMBIT": "AMBIT"}.get(broker, broker)
    rb = real_broker(x, b, broker)
    if rb and rb != broker: broker = rb
    s = None; title = b[:400]
    if broker == "AMBIT":
        if re.search(r"Coffee Can", b[:300], re.I): s = "CoffeeCanPortfolio"
        elif re.search(r"MF activity tracker|Dissecting MF Portfolio", b[:400], re.I): s = "MFActivityTracker"
        elif re.search(r"Earnings tracker", b[:400], re.I): s = "EarningsTracker"
        elif re.search(r"10[- ]minute flipbook", b[:500], re.I): s = "StrategyFlipbook"
        elif re.search(r"Activity Tracker", b[:400], re.I): s = "EconomyActivityTracker"
        elif re.search(r"Rollover analysis", b[:400], re.I): s = "DerivativesRollover"
        elif re.search(r"Weekly Derivatives", b[:400], re.I): s = "WeeklyDerivatives"
        elif re.search(r"AMBIT INSIGHTS\s+Derivative", b[:400], re.I): s = "DerivativeInsights"
        elif re.search(r"AMBIT INSIGHTS\s+Economy", b[:400], re.I): s = "Economy"
        elif re.search(r"AMBIT INSIGHTS\s+Strategy", b[:400], re.I): s = "Strategy"
        elif re.search(r"Accounting|forensic", b[:500], re.I): s = "Accounting"
        elif name.split("_")[1].startswith("Economy") or re.search(r"\bEconomy\b|\bGDP\b|inflation|RBI", b[:300], re.I): s = "Economy"
        else: s = "Strategy"
        if s == "Economy": s += topic(re.sub(r"^.*?AMBIT INSIGHTS\s+Economy", "", b[:600]))
    elif broker == "MOSL":
        if re.search(r"ECOSCOPE|Economy Observer", b[:600], re.I):
            m = re.search(r"(?:ECOSCOPE\s+)?The Economy Observer\s+(.{0,200})", b) ; s = "EcoScope" + topic(m.group(1) if m else b[:300])
        elif re.search(r"Macro-?Cap", b[:400], re.I):
            m = re.search(r"Macro-?Cap\s+(.{0,200})", b); s = "MacroCap" + topic(m.group(1) if m else "")
        elif re.search(r"Eagle Eye", b[:400], re.I): s = "EagleEye"
        elif re.search(r"Ownership analysis", b[:400], re.I): s = "OwnershipAnalysis"
        elif re.search(r"earnings at a glance|results? preview|Preview\s+\dQFY", b[:600], re.I) or pages > 150: s = "ResultsPreview"
        elif re.search(r"Interim review|Review\s+\dQFY|Nifty-500 review|\dQFY\d\d review", b[:600], re.I): s = "ResultsReview"
        elif re.search(r"ECO-|Economy \|", b[:300]) or name.split("_")[1].startswith(("Economy", "Ecoscope", "EcoScope")):
            s = "Economy" + topic(b[:300])
        else: s = "IndiaStrategy"
    else:  # KOTAK and others: keep the series, add topic for economy
        old = name.split("_")[1]
        s = old + (topic(b[:400]) if old == "Economy" else "")
    return broker, s


TOK = {  # old token -> (group folder, new token)
 "Banks": ("FinancialServices", "Banks"), "BanksGenz": ("FinancialServices", "Banks"),
 "NBFC": ("FinancialServices", "NBFCs"), "Nbfc": ("FinancialServices", "NBFCs"), "FinancialsNBFC": ("FinancialServices", "NBFCs"),
 "NBFCGold": ("FinancialServices", "NBFCsGold"), "GoldLoan": ("FinancialServices", "NBFCsGold"),
 "VehicleFinance": ("FinancialServices", "NBFCsVehicleFinance"), "NBFCProjectFinance": ("FinancialServices", "NBFCsProjectFinance"),
 "CapitalMarket": ("FinancialServices", "CapitalMarkets"), "AMC": ("FinancialServices", "AMC"), "FinancialsAMC": ("FinancialServices", "AMC"),
 "WealthManagement": ("FinancialServices", "WealthManagement"), "NonLending": ("FinancialServices", "FinancialsNonLending"),
 "FinancialsNonLending": ("FinancialServices", "FinancialsNonLending"), "DiversifiedFinancials": ("FinancialServices", "FinancialsNonLending"),
 "Financials": ("FinancialServices", "Financials"), "BFSI": ("FinancialServices", "Financials"),
 "FinTech": ("FinancialServices", "Fintech"), "Fintech": ("FinancialServices", "Fintech"),
 "Insurance": ("FinancialServices", "Insurance"), "INSURANCE": ("FinancialServices", "Insurance"), "FinancialsInsurance": ("FinancialServices", "Insurance"),
 "LifeInsurance": ("FinancialServices", "InsuranceLife"), "GeneralInsurance": ("FinancialServices", "InsuranceGeneralHealth"),
 "Oil&Gas": ("CoreIndustries", "Oil&Gas"), "GasUtilities": ("CoreIndustries", "GasUtilities"), "GasUtility": ("CoreIndustries", "GasUtilities"),
 "FuelOrEngines": ("CoreIndustries", "Oil&Gas"), "Utilities": ("CoreIndustries", "Power"), "ElectricUtility": ("CoreIndustries", "Power"),
 "RenewableEnergy": ("CoreIndustries", "Renewables"), "Metals": ("CoreIndustries", "Metals"), "Cement": ("CoreIndustries", "Cement"),
 "ConstructionMaterial": ("CoreIndustries", "Cement"), "Chemicals": ("CoreIndustries", "Chemicals"),
 "SpecialityChemicals": ("CoreIndustries", "SpecialtyChemicals"), "SpecialtyChemicals": ("CoreIndustries", "SpecialtyChemicals"),
 "CommodityChemicals": ("CoreIndustries", "CommodityChemicals"), "Agri": ("CoreIndustries", "Agri"),
 "Infra": ("InfraIndustrials", "Infrastructure"), "Infrastructure": ("InfraIndustrials", "Infrastructure"),
 "InfrastructureConstruction": ("InfraIndustrials", "Infrastructure"), "CapitalGoods": ("InfraIndustrials", "CapitalGoods"),
 "Industrials": ("InfraIndustrials", "Industrials"), "TransmissionEquipment": ("InfraIndustrials", "CapitalGoods"),
 "Defense": ("InfraIndustrials", "Defence"), "Cables&Wires": ("InfraIndustrials", "Cables&Wires"), "PlasticPipes": ("InfraIndustrials", "PlasticPipes"),
 "BuildingProducts": ("InfraIndustrials", "BuildingProducts"), "RealEstate": ("InfraIndustrials", "RealEstate"), "REIT": ("InfraIndustrials", "REITs"),
 "DataCenters": ("InfraIndustrials", "DataCenters"),
 "Technology": ("Technology", "Technology"), "Internet&SoftwareService": ("Technology", "Internet"), "TechnologyAutoER&D": ("Technology", "ERD"),
 "Internet": ("Technology", "Internet"),
 "Telecom": ("Telecom", "Telecom"), "TelecomOilGasMedia": ("Telecom", "TelecomOilGasMedia"),
 "Automobiles": ("AutomobilesAncillaries", "Automobiles"), "Automobiles&Components": ("AutomobilesAncillaries", "Automobiles"),
 "AutoAncillary": ("AutomobilesAncillaries", "AutoAncillaries"), "Autoancillaries": ("AutomobilesAncillaries", "AutoAncillaries"),
 "EMS": ("ConsumerDurables", "EMS"), "ConsumerDurables": ("ConsumerDurables", "ConsumerDurables"), "ConsumerDurable": ("ConsumerDurables", "ConsumerDurables"),
 "ConsumerDurables&Apparel": ("ConsumerDurables", "ConsumerDurables"), "ConsumerDiscretionary": ("ConsumerDurables", "ConsumerDiscretionary"),
 "ConsumerPaints": ("ConsumerDurables", "Paints"), "Retail": ("ConsumerDurables", "Retail"), "ValueFashionRetail": ("ConsumerDurables", "RetailValueFashion"),
 "Luggage": ("ConsumerDurables", "Luggage"), "Textiles": ("ConsumerDurables", "Textiles"), "QSR": ("ConsumerDurables", "QSR"),
 "Consumer": ("ConsumerStaples", "Consumer"), "ConsumerStaples": ("ConsumerStaples", "ConsumerStaples"), "ConsumerLiquor": ("ConsumerStaples", "Liquor"),
 "Healthcare": ("Healthcare", "Healthcare"), "HealthCare": ("Healthcare", "Healthcare"), "HEALTHCARE": ("Healthcare", "Healthcare"),
 "Pharmaceuticals": ("Healthcare", "Pharma"), "HealthCareServices": ("Healthcare", "Hospitals"),
 "Hotels": ("TravelLeisure", "Hotels"), "Hotels&Restaurants": ("TravelLeisure", "Hotels"), "Aviation": ("TravelLeisure", "Aviation"),
 "Travel": ("TravelLeisure", "Travel"), "Travel&Tourism": ("TravelLeisure", "Travel"), "Media": ("TravelLeisure", "Media"),
 "Ports": ("LogisticsOther", "Ports"), "Logistic": ("LogisticsOther", "Logistics"),
 "Accounting": ("Thematic", "Accounting"), "ESG": ("Thematic", "ESG"),
}

# generic tokens refined by content (title area of the report)
REFINE = {
 "Insurance": [(r"life insur|\bVNB\b|\bAPE\b|protection|annuit", "InsuranceLife"), (r"general insur|health insur|motor|\bGDPI\b|non-life", "InsuranceGeneralHealth")],
 "Power": [(r"solar|renewable|wind|\bALMM\b|module|cell", "Renewables"), (r"transmission|\bT&D\b", "PowerTransmission")],
 "Healthcare": [(r"hospital|bed|ARPOB|diagnostic", "Hospitals"), (r"\bCDMO\b|CRDMO", "CDMO"), (r"\bIPM\b|pharma|formulation|\bAPI\b|USFDA|generic", "Pharma")],
 "Technology": [(r"\bER&D\b|engineering R&D|engineering services", "ERD"), (r"\bIT services\b|IT Services|Indian IT\b|\bIT:|deal (wins|TCV)|\bTCV\b|Tier[- ]?[12]", "ITServices")],
 "Financials": [(r"\bbanks?\b", "Banks"), (r"\bNBFC", "NBFCs"), (r"\bAMC|mutual fund", "AMC"), (r"insur", "Insurance")],
 "ConsumerDurables": [(r"\bRAC\b|room air|appliance|fans|lighting", "Appliances"), (r"jewel", "Jewellery"), (r"paint", "Paints"), (r"apparel|textile", "Textiles")],
}


def refine(tok, b):
    for pat, new in REFINE.get(tok, []):
        if re.search(pat, b[:350], re.I):
            return new
    return tok

for _g, _t in list(TOK.values()):
    TOK.setdefault(_t, (_g, _t))


def sector_target(name, text=""):
    """(group folder, sub-sector token) for a compact sector name, refined by the report's opening text; (None, None) if unknown."""
    if name in TOK:
        g, t = TOK[name]
    else:
        hit = [(k, v) for k, v in TOK.items() if k.lower() == (name or "").lower()]
        if not hit:
            hit = [(k, v) for k, v in sorted(TOK.items(), key=lambda kv: -len(kv[0])) if len(k) >= 4 and (name or "").lower().startswith(k.lower())]
        if not hit:
            return None, None
        g, t = hit[0][1]
    return g, refine(t, " ".join(text.split()))


def macro_target(name, broker, texts, pages=0):
    """Series name for a macro/strategy report: name = splitter's first guess, texts = its opening pages."""
    x = dict(name=f"00000000_{name}_{broker}.pdf", p=list(texts)[:3], pages=pages)
    rb, s = macro_series(x)
    return s
