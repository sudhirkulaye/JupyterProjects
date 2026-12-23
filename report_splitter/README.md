# report_splitter

Files the reports inside the daily AMBIT Insights / AMBIT Results Insights and MOSL Morning India PDFs.
It replaces PdfSplitter + the AMBITReport/MOSLReport sheets of PropertyFileGenerator.xlsx + MOSLPDFExtractor
+ QuarterlyReportOrganizer for these two brokers. Run by Claude on request ("extract AMBIT / MOSL / both").

## Where things go (Sudhir's rules)
- Company report: `CompanyResearchReports\FYyyQn\<Industry>\FYyyQn_TICKER_BROKER.pdf`, later ones `_1`, `_2`...
  Quarter (Sudhir, 15 Dec 2026; `universe.report_quarter`): a results report goes to its results quarter
  (`FY27Q3_TICKER_BROKER.pdf`, folder created if new). Any other report goes to the ticker's latest results quarter:
  FY27Q2 (`FY27Q2_TICKER_BROKER_n.pdf`) while its Q3 result is awaited, FY27Q3 once its Q3 result report is filed.
  A ticker never filed (or not for over a quarter) follows the season quarter: the newest folder holding reports for
  at least `config.SEASON_SHARE` (50%) of the tickers of the folder before it. Industry = Sudhir's classification:
  the ticker's group in `AnalystVeiwInsight.xlsx` ConsolidatedView (col B), mapped to a report folder by
  `stock_universe_tool\broker_industry_map.FOLDER_TO_GROUP` (every col B group has its own folder there, e.g. Textiles, LightElectricals,
  RoadEPC, NBFCsGold, Stationery, OnlineTravel, RealEstateFlexWorkspace; a folder not created yet is created on save;
  PACKAGING & PLASTICS -> OtherChemicals, see `universe.GROUP_FOLDER_EXTRA`). If that folder differs from the folder the
  ticker was filed in last, the plan item is an `ask` (older files are never moved by this tool). With no group, or a
  group with no folder, the last-filed folder is used (newest quarter first); a new ticker gets the folder most used by
  its BSE-industry peers and is confirmed with Sudhir. Tickers are NSE symbols (BSE code only where there is no NSE symbol), from `stock_universe`.
- Sector report: `Sector\<Group>\YYYYMMDD_<SubSector>_BROKER[_n].pdf`. Group = one of the 11 groups of the Sectors page
  (FinancialServices, CoreIndustries, InfraIndustrials, Technology, Telecom, AutomobilesAncillaries, ConsumerDurables,
  ConsumerStaples, Healthcare, TravelLeisure, LogisticsOther) or Thematic (Accounting, ESG); SubSector e.g. Banks,
  InsuranceLife, Renewables (`naming.TOK` + `naming.REFINE`, refined by the report's opening text).
- Economy / strategy: `MacroEconomy\YYYYMMDD_<Series><Topic>_BROKER[_n].pdf`. Series = recurring publication (EcoScope,
  MacroCap, EagleEye, ResultsPreview, StrategyFlipbook, MFActivityTracker, WeeklyDerivatives...), Topic = data release
  (CPI, GDP, GST, RBIPolicy...) where there is one (`naming.macro_series`). YYYYMMDD = the daily's date.
- All existing Sector and MacroEconomy PDFs were renamed this way on 23 Dec 2026; old -> new list:
  `03DailyData\BonusSplitIPO\scripts\RenameMacroSector_20261223_list.txt`.
- MOSL Fund Folio (monthly MF tracker): `C:\MyDocuments\03Business\05ResearchAndAnalysis\MutualFunds\MOSLFundFolio\YYYYMMDD_FundFolio_MOSL.pdf`
  (`rules.MACRO_DIR_OVERRIDE`; saved since 14 Dec 2026, skipped before).
- Other recurring MOSL reports -> `ResearchReports\OtherReports\MOSL\<subfolder>\YYYYMMDD_<Name>_MOSL.pdf`
  (`rules.MACRO` + `rules.MACRO_DIR_OVERRIDE`): Bulls & Bears valuations handbook -> `Bulls&Bear` (Bulls&BearsValuationsHandbook),
  Strategy Voices -> `VOICE` (VOICE), Management Says -> `ManagementSays`, Wealth Creation -> `WealthCreation`,
  Alpha Strategist -> `Other`. Thematic reports stay sector reports (`Sector\<folder>`) and are confirmed with Sudhir.
- Never saved: AMBIT Ten Interesting Things, Fortnightly Channel Checks, Whatsupp (see `rules.py` EXCLUDE).
- Never overwrites: the name gets the next free `_n` at apply time; a report already filed (same first page,
  or identical download) is marked `exists` and skipped.

## How each report is produced
- AMBIT: pages split from the daily (index on page 1 -> start page by title; price-chart, disclaimer and
  derivatives/flipbook insert pages left out). If page 1 links the entry to ambitresearch.co, the daily has only
  an excerpt: in Sudhir's signed-in Chrome, open the ambitresearch.co dashboard and run the JS that `run.py browser`
  prints (fetch with the page session, save via a download link -> `Downloads\RS_<file>.pdf`, no Save As dialog),
  then `ingest`. Do not use the PDF viewer's download icon: it always asks where to save.
- AMBIT one-page inserts (Derivatives Insights, MF tracker, 10-minute flipbook, Activity tracker; pages marked
  "PRIVATE & CONFIDENTIAL") are excerpts. The full PDFs are the "Click here for details" links in AMBIT's
  "Ambit Insights <date>" email (Gmail). Each link is a datazoic tracker whose base64 `data` holds the real
  `https://prismlinks-ambit.datazoic.com/ambit/prod/<uuid>.pdf`, which downloads without login. Save those full
  PDFs under the planned names instead of the one-page excerpts.
  AMBIT stamps every download, so duplicates are spotted by content (page count + text), not by bytes.
- MOSL: the page's link to ftp.motilaloswal.com is downloaded (no login; latest-dated link wins; PGnnn = page count
  checked). Reports with no link (auto monthly volumes, 1-page EcoScope, Angel One business update) are split from
  the daily; they are found from the page-1 "Other Updates" list.

## Commands (python run.py ...)
```
plan ambit|mosl|both [--date 20261211]   build + print the plan (work/plans/<daily>.json); writes no report
pages <daily part> [3-10]                page heads and links, to check a range
set <plan> <id> ticker=X folder=Y name=Z pages=3-10 kind=skip|company|sector|macro source=split|download|browser
apply <plan> [--ids 1,2]                 file all 'planned' items
browser <plan>                           AMBIT links still to fetch in Chrome
downloads --minutes 30                   PDFs Chrome just saved to Downloads
ingest <plan> <id> <file>                copy a downloaded PDF to its place
verify <plan>                            each output exists, page count, company name on page 1-2
learn-aliases | refresh-universe         rebuild broker code -> ticker map / stock_universe cache
```
Statuses: planned, browser (needs Chrome), ask (Claude confirms with Sudhir), check (listed on page 1, pages not
found), exists (already filed), skip (excluded), done, failed.

## Work folder (not in git)
`work/stock_universe.csv`, `work/aliases.json` (MSIL->MARUTI, KKC->CUMMINSIND...), `work/sector_map.json`,
`work/plans/*.json`, `work/log.csv` (every file written).

## End of every run (Sudhir's rule, 14 Dec 2026)
A run may be started by another Claude ("Claude Duet") that processes the files next. Finish every extraction with
the full list of files saved, with full paths (`run.py verify <plan>` prints them), and say which AMBIT one-pagers
were replaced by the full report from the email link. Verify shows CHECK (pages != 1) for those replaced
one-pagers; that is expected.
