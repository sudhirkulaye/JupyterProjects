"""Three-way industry sync: AnalystVeiwInsight.xlsx ConsolidatedView vs watchlists.properties vs broker PDF folders."""
import sys, re, collections, datetime as dt
from pathlib import Path
sys.path.insert(0, r"C:\MyDocuments\03Business\02workspace\JupyterProjects\stock_universe_tool")
import stock_universe_tool as t, broker_industry_map as b

WL = Path(r"C:\MyDocuments\03Business\11Property\website\watchlists.properties")
excel = t.load_excel()
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())

# watchlist section -> broker group, via the matching report folder name
SEC_FIX = {"FinancialServices_Microfinance": "FinancialServices-MFIMicrofinance",
           "FinancialServices_InfraFinancePSU": "FinancialServices-InfrastructureFinancePSU",
           "FinancialServices_AMCServices": "FinancialServices-AMCRelatedService",
           "FinancialServices_WealthManagement": "FinancialServices-WealthMgmtStockBroking",
           "CoreIndustries_UtilitiesThermal": "CoreIndustries-UtilitiesThermalConventional",
           "CoreIndustries_RenewableIPPs": "CoreIndustries-UtilitiesRenewableIPPs",
           "CoreIndustries_SolarManufacturers": "CoreIndustries-SolarDCRManufacturers",
           "CoreIndustries_Agrochemicals": "CoreIndustries-AgrochemicalsFertilizers",
           "CoreIndustries_PackagingPlastics": "CoreIndustries-OtherChemicals",
           "InfraIndustrials_DiversifiedInfraIncubator": "InfraIndustrials-DiversifiedInfra",
           "InfraIndustrials_ElectricalEquipment": "InfraIndustrials-ElectricalEquipmentEnergySystems",
           "InfraIndustrials_IndustrialMachinery": "InfraIndustrials-IndustrialMachineryEngines",
           "InfraIndustrials_HomeBuildingPipes": "InfraIndustrials-HomeBuildingPipesTubes",
           "InfraIndustrials_RealEstateCommercial": "InfraIndustrials-RealEstateCommercialREITs",
           "Technology_ER&DTech": "Technology-TechnologyERD",
           "Technology_ITDistributionSupplyChain": "Technology-ITDistribution&SupplyChain",
           "Automobiles_Auto4W": "AutomobilesAncillaries-Automobiles4Wheelers",
           "Automobiles_Auto2W": "AutomobilesAncillaries-Automobiles2Wheelers",
           "Automobiles_AutoEV": "AutomobilesAncillaries-AutomobilesEV",
           "Automobiles_AutoCV": "AutomobilesAncillaries-AutomobilesCV",
           "Automobiles_AutoAncillaries": "AutomobilesAncillaries-AutoAncillaries",
           "Automobiles_AutoTyres": "AutomobilesAncillaries-AutoTyres",
           "Automobiles_AutoBatteries": "AutomobilesAncillaries-AutoBatteries",
           "Healthcare_HealthcareEquipment": "Healthcare-EquipmentSupplies",
           "Healthcare_HealthcareServicesBPOIT": "Healthcare-ServicesBPOIT",
           "Logistics_Logistics": "LogisticsOther-Logistics", "TravelLeisure_OnlineTravelPlatforms": "TravelLeisure-OnlineTravel",
           "Logistics_BusinessServices": "LogisticsOther-BusinessServices"}
SEC_GROUP = {"ConsumerStaples_NonAlcoholicBeverages": "NON ALCOHOLIC BEVERAGES", "ETFs_ETFs": "ETFs",
             "CoreIndustries_PackagingPlastics": "PACKAGING & PLASTICS"}
FOLDER_BY_NORM = {norm(f): f for f in b.FOLDER_TO_GROUP}
GROUP_TO_FOLDER = {}
for f, g in b.FOLDER_TO_GROUP.items():
    GROUP_TO_FOLDER.setdefault(g, f)
GROUP_TO_FOLDER["PACKAGING & PLASTICS"] = "CoreIndustries-OtherChemicals"

sec, wl = None, collections.OrderedDict()
for line in WL.read_text(encoding="utf-8").splitlines():
    m = re.match(r"\[(\d+)_(.+)\]", line.strip())
    if m:
        sec = (int(m.group(1)), m.group(2)); continue
    if line.startswith("tickers=") and sec:
        wl[sec] = [x for x in line.strip()[8:].split(",") if x]
sec_group, unmapped = {}, []
for (n, name) in wl:
    if n < 100:
        continue
    if name in SEC_GROUP:
        sec_group[name] = SEC_GROUP[name]; continue
    f = SEC_FIX.get(name) or FOLDER_BY_NORM.get(norm(name.replace("_", "-")))
    if f and f in b.FOLDER_TO_GROUP:
        sec_group[name] = b.FOLDER_TO_GROUP[f]
    else:
        unmapped.append(name)
wl_grp = collections.defaultdict(list)
for (n, name), ts in wl.items():
    if n >= 100:
        for x in ts:
            wl_grp[x].append(sec_group.get(name, name))

# every PDF (all quarters), per ticker
REP = t.REPORTS_DIR
pdfs = collections.defaultdict(list)
TRACK_BROKERS = {"AMBIT", "MOSL"}   # Sudhir 2026-12-20: section C counts only these brokers
tracked_pdfs = collections.defaultdict(list)
for qdir in REP.glob("FY??Q?"):
    for fdir in qdir.iterdir():
        if fdir.is_dir():
            for f in fdir.glob("*.pdf"):
                m = re.match(r"(FY\d\dQ\d)_(.+?)_([A-Za-z]+)(?:_\d+)?\.pdf$", f.name)
                if m:
                    pdfs[m.group(2)].append((qdir.name, fdir.name, f.name))
                    if m.group(3).upper() in TRACK_BROKERS:
                        tracked_pdfs[m.group(2)].append((qdir.name, fdir.name, f.name))

out = [f"# Industry sync check - {dt.date.today()}", "",
       "Sources: AnalystVeiwInsight.xlsx ConsolidatedView (col B sub-industry), website\\watchlists.properties "
       "(industry sections 101+), ResearchReports\\CompanyResearchReports\\FY*Q*\\<folder>\\ PDFs. Nothing was moved.", ""]
if unmapped:
    out += ["Watchlist sections with no matching report folder: " + ", ".join(unmapped), ""]

# A: Excel vs watchlist
a = []
for x in sorted(set(excel) | set(wl_grp)):
    xg = excel.get(x, (None, None, None))[1]
    wg = wl_grp.get(x, [])
    if xg and not wg:
        a.append(f"| {x} | {xg} | (not in an industry section) |")
    elif wg and not xg:
        a.append(f"| {x} | (not on ConsolidatedView) | {', '.join(wg)} |")
    elif xg and xg not in wg:
        a.append(f"| {x} | {xg} | {', '.join(wg)} |")
out += ["## A. ConsolidatedView vs watchlists.properties", ""]
out += (["| ticker | ConsolidatedView | watchlist section |", "|---|---|---|"] + a) if a else ["All in step."]
out += [""]

# B: PDFs filed in a folder other than the stock's ConsolidatedView group
b_rows, moves = [], []
for x, lst in sorted(pdfs.items()):
    xg = excel.get(x, (None, None, None))[1] or (wl_grp.get(x) or [None])[0]
    if not xg:
        continue
    want = GROUP_TO_FOLDER.get(xg)
    wrong = [(q, f, n) for q, f, n in lst if b.FOLDER_TO_GROUP.get(f) != xg and not (xg == "PACKAGING & PLASTICS" and f == want)]
    if wrong and want:
        qs = sorted({q for q, _, _ in wrong})
        folders = sorted({f for _, f, _ in wrong})
        b_rows.append(f"| {x} | {xg} | {', '.join(folders)} | {want} | {len(wrong)} ({qs[0]}..{qs[-1]}) |")
        moves += [f"{q}\\{f}\\{n} -> {q}\\{want}\\{n}" for q, f, n in wrong]
out += ["## B. Broker PDFs in a different industry folder than ConsolidatedView (suggested move)", ""]
out += (["| ticker | ConsolidatedView group | PDFs now in | suggested folder | PDFs (quarters) |", "|---|---|---|---|---|"] + b_rows) if b_rows else ["None."]
out += [""]

# C: broker-covered (FY27 reports) but on neither list
c_rows = []
RECENT_Q = set(sorted(d.name for d in REP.glob("FY??Q?") if d.is_dir())[-4:])   # Sudhir 2026-12-20: last 4 quarters only
for x, lst in sorted(tracked_pdfs.items()):
    if x in excel or x in wl_grp:
        continue
    q, f, _ = max(lst)
    if q in RECENT_Q:
        c_rows.append(f"| {x} | {q} | {f} |")
out += ["## C. Covered by AMBIT/MOSL reports in the last 4 quarters (" + ", ".join(sorted(RECENT_Q)) + ") but on neither ConsolidatedView nor watchlist", "",
        "Could be deliberate (e.g. the NOT TRACKED list); listed so you can decide.", ""]
out += (["| ticker | latest report | folder |", "|---|---|---|"] + c_rows) if c_rows else ["None."]
out += [""]

# D: tracked but no broker PDF
d = sorted(x for x in set(excel) | set(wl_grp) if x not in pdfs and (excel.get(x, (0, 0, 0))[1] or "") != "ETFs" and "ETFs" not in wl_grp.get(x, []))
out += ["## D. On ConsolidatedView / watchlist with no broker PDF", "", ", ".join(d) or "None.", ""]
out += ["## Suggested PDF moves (full list)", "", "```"] + moves + ["```", ""]
p = Path(sys.argv[1])
p.write_text("\n".join(out), encoding="utf-8")
print(p, "A", len(a), "B", len(b_rows), "moves", len(moves), "C", len(c_rows), "D", len(d))

