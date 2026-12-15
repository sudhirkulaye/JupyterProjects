r"""stock_universe tool: writes SQL (never runs it) to keep stock_universe classified and to carry ticker changes.

    python stock_universe_tool.py cleanup                one-time / periodic: every Screener-watchlist stock with
                                                         mcap >= 5,000 Cr or broker coverage
    python stock_universe_tool.py stock JPL [HDBFS ...]  new IPO or existing stock: fill codes, names, industry,
                                                         asset class, price, mcap from the latest Screener file +
                                                         NSE/BSE bhavcopy (INSERT if the ticker is not there yet)
        --name "Jio Platforms Ltd"  --short "Jio Platforms"  --group "TELECOM"  --subind 50102010  --ticker5 JPL
    python stock_universe_tool.py rename ICICIPRULI ICICILIFE [--name ...] [--short ...]
                                                         ticker change: every table that holds the old ticker
    python stock_universe_tool.py check                  list problems only (no SQL)

Output: C:\MyDocuments\03Business\03DailyData\BonusSplitIPO\scripts\<yyyymmdd_hhmm>_<what>.sql
        + _report.md (what changes and why) + _changes.csv (one row per changed field).
Run the .sql in MySQL Workbench on each laptop's database. The tool only reads MySQL.
--validate also runs EXPLAIN on every generated statement (read-only syntax / column check).

Industry rule (AMBIT first, then MOSL, as grouped in AnalystVeiwInsight.xlsx ConsolidatedView and the
CompanyResearchReports folders): see broker_industry_map.py.
Asset class bands (Rs Cr, Screener market cap): see BANDS below.
"""
import argparse
import collections
import csv
import datetime as dt
import difflib
import glob
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, r"C:\MyDocuments\03Business\02workspace\JupyterProjects\DataBaseAccess")

import broker_industry_map as bim  # noqa: E402

DAILY = Path(r"C:\MyDocuments\03Business\03DailyData")
SCREENER_DIR = DAILY / "ScreenerDaily"
NSE_DIR = DAILY / "NseData"
BSE_DIR = DAILY / "BseData"
OUT_DIR = Path(os.environ.get("SU_TOOL_OUT", DAILY / "BonusSplitIPO" / "scripts"))
RESEARCH = Path(r"C:\MyDocuments\03Business\05ResearchAndAnalysis\StockInvestments")
INSIGHT_XLSX = RESEARCH / "CoworkProject" / "ResearchIntelligence" / "AnalystVeiwInsight.xlsx"
REPORTS_DIR = RESEARCH / "ResearchReports" / "CompanyResearchReports"
KB_DIR = RESEARCH / "CoworkProject" / "KnowledgeBase" / "stocks"

# Market cap -> asset_classid, AMFI style (Sudhir, 2026-12-13): rank by Screener market cap, top 100 Large,
# 101-250 Mid, 251-500 Small, rest Micro. The Rs Cr floors below are replaced at run time by the market cap of the
# stock at rank 100 / 250 / 500 in the latest Screener file (the watchlist holds the whole top 500). They are only
# used as-is if the Screener file cannot be read. AMFI itself ranks on 6-month average mcap (Jul-2026 list:
# Large >= ~1,06,000 Cr, Mid >= ~33,600 Cr), so a few stocks near a cut-off can differ from AMFI's list.
AMFI_RANKS = [(100, 406010, "Large Cap"), (250, 406020, "Mid Cap"), (500, 406030, "Small Cap")]
BANDS = [(106000, 406010, "Large Cap"), (33600, 406020, "Mid Cap"), (13000, 406030, "Small Cap"), (0, 406040, "Micro Cap")]
EQUITY_CLASSES = {0, 406010, 406020, 406030, 406040, 406060}
SCOPE_MIN_MCAP = 5000

# Tables whose `ticker` column is a stock symbol, found at run time (information_schema), minus these:
NOT_STOCK_TICKER_TABLES = {"stock_universe", "index_monthly_returns", "index_statistics", "index_valuation"}
# On a key clash (both symbols have a row for the same date/quarter) the row under the NEW symbol is kept and the old
# one deleted in these tables (data re-derived or re-loaded daily). Elsewhere a clash is only reported.
DERIVED_TABLES = {"stock_price_movement", "stock_price_movement_history", "consensus_weekly_score", "yahoo_consensus",
                  "stock_split_probability", "stock_quarter", "stock_pnl", "stock_balancesheet", "stock_cashflow",
                  "stock_valuation", "consensus_broker_view", "stock_analyst_reco"}
SCREENER_NAME_TABLES = ["daily_data_s", "daily_data_s_bkp"]      # column `name` = Screener code (= ticker5)
RAW_PRICE_TABLES = [("nse_price_history", "nse_ticker"), ("bse_price_history", "bse_ticker")]  # left as traded

ACRONYMS = set("""ABB ACC AU BEL BEML BHEL BPCL BSE CAMS CDSL CEAT CESC CG CRISIL DCB DLF EPL GAIL GE GHCL GMR GMM HAL
HCL HDB HDFC HPCL ICICI ICRA IDBI IDFC IEX IFCI IIFL IKS INOX IRB IRCON IRCTC IREDA IRFC ITC ITI JBM JK JSW KEC KEI
KFIN KNR KPI KPIT KPR LG LIC LT LTI MAS MCX MMTC MOIL MRF MRPL MSTC NBCC NCC NHPC NIIT NLC NMDC NOCIL NSDL NSE NTPC
ONGC PB PCBL PFC PI PNB PNC PTC PVR RBL REC RHI RITES RR SBI SBFC SIS SJVN SKF SRF TBO TCI TCS TD TTK TVS UPL UTI
VIP VRL VST ZF DOMS GVT BASF KRBL HFCL EIH NESCO FACT AWL MRPL LMW""".split())
SMALL_WORDS = {"and", "of", "the", "for", "in", "on"}


# ----------------------------------------------------------------------------------------------- small helpers
def q(v):
    if v is None:
        return "NULL"
    if isinstance(v, (int, float)):
        return str(v)
    return "'" + str(v).replace("\\", "\\\\").replace("'", "''") + "'"


def latest(path, pattern):
    files = sorted(glob.glob(str(path / pattern)))
    if not files:
        sys.exit(f"No {pattern} in {path}")
    return Path(files[-1])


def strip_ltd(name):
    return re.sub(r"[\s,.]*(Limited|Ltd\.?|LTD\.?|LIMITED)\s*$", "", name or "").strip()


def nice_case(text):
    out = []
    for w in text.split():
        core = re.sub(r"[^A-Za-z0-9&]", "", w)
        up = core.upper()
        if up in ACRONYMS or re.search(r"\d", core) or "&" in core or (len(core) <= 5 and not re.search(r"[AEIOU]", up)):
            out.append(w.upper())
        elif core.lower() in SMALL_WORDS and out:
            out.append(w.lower())
        else:
            out.append("-".join(p[:1].upper() + p[1:].lower() for p in w.split("-")))
    return " ".join(out).replace("(india)", "(India)")


def full_name(name):
    """'Xyz Limited' / 'XYZ LTD.' / 'Xyz Limited (Abc)' -> 'Xyz Ltd' / 'Xyz (Abc) Ltd' (company name, Ltd at the end)."""
    if not name:
        return ""
    if name.isupper():
        name = nice_case(name)
    base = re.sub(r"\s+", " ", re.sub(r"(?i)\b(limited|ltd)\b\.?", "", name)).strip(" ,.")
    if re.search(r"\b(trust|reit|invit|etf|fund)\b", base, re.I):
        return base
    return base + " Ltd"


def exchange_name(bse_x, nse_x):
    """(name, complete?) BSE names are cut at 30 characters, NSE names at 25 with abbreviations."""
    b, n = (bse_x or {}).get("name", ""), (nse_x or {}).get("name", "")
    for x in (b, n):
        if x and (re.search(r"(LTD\.?|LIMITED|TRUST|REIT|INVIT)\s*$", x.upper()) and len(x) < (30 if x is b else 25)
                  or len(x) < (29 if x is b else 24)):
            return x, True
    return (b or n), False


def is_placeholder(row, ticker):
    """Row added by ap_process_stat_calculation: name = short_name = NSE symbol."""
    n = ((row or {}).get("name") or "").strip()
    return not n or n.upper() in {ticker.upper(), ((row or {}).get("nse_code") or "").upper()} or (
        n.isupper() and " " not in n)


def similar(a, b):
    norm = lambda s: re.sub(r"[^a-z0-9 ]", "", strip_ltd(s).lower().replace("&", " and ").replace("(india)", "india"))
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def set_amfi_bands(screener):
    caps = sorted((r["mcap"] for r in screener if r.get("mcap")), reverse=True)
    if len(caps) < AMFI_RANKS[-1][0]:
        return
    BANDS[:] = [(caps[rank - 1], cid, lab) for rank, cid, lab in AMFI_RANKS] + [(0, 406040, "Micro Cap")]


def band(mcap):
    for floor, cid, label in BANDS:
        if mcap is not None and mcap >= floor:
            return cid, label
    return 406040, "Micro Cap"


# ----------------------------------------------------------------------------------------------- data sources
def db_connect():
    import db_config
    return db_config.get_connection()


def rows(cur, sql, args=None):
    cur.execute(sql, args or ())
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def load_screener():
    f = latest(SCREENER_DIR, "*ScreenerDaily.csv")
    d = dt.datetime.strptime(f.name[:8], "%Y%m%d").date()
    out = []
    with open(f, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            nse = (r.get("NSE Code") or "").strip()
            bse = re.sub(r"\.0$", "", (r.get("BSE Code") or "").strip())
            key = nse or bse
            mcap = float(r["Market Capitalization"]) if r.get("Market Capitalization") else None
            price = float(r["Current Price"]) if r.get("Current Price") else None
            out.append(dict(key=key, nse=nse, bse=bse, isin=(r.get("ISIN Code") or "").strip(), sname=r["Name"],
                            industry=(r.get("Industry") or "").strip(), group=(r.get("Industry Group") or "").strip(),
                            mcap=mcap, price=price))
    return f, d, out


def load_bhav():
    """ISIN -> exchange info from the latest NSE and BSE UDiFF bhavcopies (names, BSE code, close)."""
    nse, bse = {}, {}
    fn = latest(NSE_DIR, "BhavCopy_NSE_CM_*.csv")
    with open(fn, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["SctySrs"] in ("EQ", "BE", "BZ", "SM", "ST", "RR", "IV", "E1"):
                nse[r["ISIN"]] = dict(symbol=r["TckrSymb"], name=r["FinInstrmNm"], series=r["SctySrs"],
                                      close=float(r["ClsPric"] or 0))
    fb = sorted(glob.glob(str(BSE_DIR / "BhavCopy_BSE_CM_*.CSV")) + glob.glob(str(BSE_DIR / "BhavCopy_BSE_CM_*.csv")))[-1]
    with open(fb, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            bse[r["ISIN"]] = dict(code=r["FinInstrmId"], symbol=r["TckrSymb"], name=r["FinInstrmNm"],
                                  close=float(r["ClsPric"] or 0))
    return nse, bse


def load_excel():
    """AnalystVeiwInsight.xlsx ConsolidatedView: ticker -> (industry, sub-industry, display name)."""
    try:
        import openpyxl
        wb = openpyxl.load_workbook(INSIGHT_XLSX, read_only=True, data_only=True)
        ws = wb["ConsolidatedView"]
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: cannot read {INSIGHT_XLSX.name} ({e}); using report folders only")
        return {}
    out, ind, sub = {}, None, None
    for i, r in enumerate(ws.iter_rows(min_row=2, max_col=4, values_only=True)):
        a, b, stock, tick = (str(x).strip() if x is not None else "" for x in r)
        if a:
            ind = a.replace("\u2550", "").strip()
        if b and not tick:
            sub = b
        if tick:
            out[tick] = (ind, sub, stock)
    wb.close()
    return out


def load_coverage():
    """Report PDFs FY*Q*/<folder>/FY*Q*_TICKER_BROKER.pdf -> ticker: {'brokers': {broker: q}, 'folder': latest}."""
    cov = collections.defaultdict(lambda: {"brokers": {}, "folder": None, "q": ""})
    if not REPORTS_DIR.exists():
        return cov
    for qdir in REPORTS_DIR.glob("FY??Q?"):
        for fdir in qdir.iterdir():
            if not fdir.is_dir():
                continue
            for f in fdir.glob("*.pdf"):
                m = re.match(r"(FY\d\dQ\d)_(.+?)_([A-Za-z]+)(?:_\d+)?\.pdf$", f.name)
                if not m:
                    continue
                t, b = m.group(2), m.group(3).upper()
                c = cov[t]
                c["brokers"][b] = max(c["brokers"].get(b, ""), qdir.name)
                if qdir.name >= c["q"]:
                    c["q"], c["folder"] = qdir.name, fdir.name
    return cov


class Ctx:
    """Everything one run needs, loaded once."""

    def __init__(self, need_sources=True):
        self.conn = db_connect()
        self.cur = self.conn.cursor()
        self.db_label = "{} on {}".format(*rows(self.cur, "SELECT DATABASE() d, @@hostname h")[0].values())
        self.su = {r["ticker"]: r for r in rows(self.cur, "SELECT * FROM stock_universe")}
        self.su_by_isin = {r["isin_code"]: r for r in self.su.values() if r["isin_code"]}
        self.su_by_t5 = {}
        for r in self.su.values():
            if r["ticker5"]:
                self.su_by_t5.setdefault(r["ticker5"], r)
        self.subind = {r["subindustryid"]: r for r in rows(self.cur, "SELECT * FROM subindustry")}
        for sid, s, i, n in bim.NEW_SUBINDUSTRIES:
            self.subind.setdefault(sid, dict(subindustryid=sid, sector_name_display=s, industry_name_display=i,
                                             sub_industry_name_display=n, new=True))
        if need_sources:
            self.screener_file, self.screener_date, self.screener = load_screener()
            self.scr_by_key = {r["key"]: r for r in self.screener if r["key"]}
            set_amfi_bands(self.screener)
            self.scr_by_isin = {r["isin"]: r for r in self.screener if r["isin"]}
            self.nse, self.bse = load_bhav()
            self.excel = load_excel()
            self.cov = load_coverage()
        self._peer = None
        self.name_notes = []

    # ------------------------------------------------------------------ matching
    def su_row_for(self, s):
        """stock_universe row for a Screener row: ISIN first, then ticker5, then ticker."""
        return (self.su_by_isin.get(s["isin"]) if s["isin"] else None) or self.su_by_t5.get(s["key"]) or self.su.get(s["key"])

    def broker_group(self, ticker):
        if ticker in self.excel and self.excel[ticker][1]:
            return self.excel[ticker][1], "Excel ConsolidatedView"
        c = self.cov.get(ticker)
        if c and c["folder"]:
            g = bim.FOLDER_TO_GROUP.get(c["folder"])
            return (g, f"report folder {c['q']}\\{c['folder']}") if g else (None, f"unmapped folder {c['folder']}")
        return None, ""

    def covered(self, ticker):
        return ticker in self.excel or bool(self.cov.get(ticker) and self.cov[ticker]["brokers"])

    # ------------------------------------------------------------------ classification
    def _group_id(self, ticker, current):
        if ticker in bim.OVERRIDES:
            sid, why = bim.OVERRIDES[ticker]
            return sid, f"override: {why}"
        grp, src = self.broker_group(ticker)
        if grp and grp in bim.GROUPS:
            default, allowed = bim.GROUPS[grp]
            if current in allowed or current == default:
                return current, f"broker group '{grp}' ({src}), current code accepted"
            return default, f"broker group '{grp}' ({src})"
        if grp:
            return None, f"broker group '{grp}' not in broker_industry_map.GROUPS"
        return None, ""

    def peer_table(self):
        """Screener Industry -> Counter of subindustryid over broker-covered stocks (after the broker rule)."""
        if self._peer is None:
            self._peer = collections.defaultdict(collections.Counter)
            for s in self.screener:
                r = self.su_row_for(s)
                t = r["ticker"] if r else s["key"]
                if not self.covered(t):
                    continue
                sid, _ = self._group_id(t, (r or {}).get("subindustryid") or 0)
                if sid:
                    self._peer[s["industry"]][sid] += 1
        return self._peer

    def classify(self, ticker, current, screener_industry, forced=None):
        if forced:
            return forced, "given on the command line"
        sid, why = self._group_id(ticker, current)
        if sid:
            return sid, why
        valid = current and current in self.subind and current != 0
        peers = self.peer_table().get(screener_industry, collections.Counter())
        total = sum(peers.values())
        top, n = (peers.most_common(1)[0] if peers else (None, 0))
        if top and n >= 3 and n / total >= 0.75 and top != current:
            return top, f"peer rule: {n}/{total} broker-covered '{screener_industry}' stocks use {top}"
        if valid:
            return current, why or "not broker-covered, current code kept"
        if top:
            return top, f"peer rule (weak): {n}/{total} '{screener_industry}' stocks use {top}"
        return 0, "NO CODE: not covered and no peers - set by hand (--subind)"

    def sub_label(self, sid):
        s = self.subind.get(sid)
        return f"{sid} {s['sector_name_display']} / {s['sub_industry_name_display']}" if s else f"{sid} ?"


# ----------------------------------------------------------------------------------------------- SQL builders
class Script:
    def __init__(self, ctx, title):
        self.ctx, self.title = ctx, title
        self.sql, self.report, self.changes, self.warn = [], [], [], []

    def add(self, s):
        self.sql.append(s)

    def comment(self, s):
        self.sql.append("-- " + s)

    def write(self, what, validate=False):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        base = OUT_DIR / f"{dt.datetime.now():%Y%m%d_%H%M}_{what}"
        head = [f"-- {self.title}",
                f"-- Generated {dt.datetime.now():%Y-%m-%d %H:%M} by stock_universe_tool.py from database {self.ctx.db_label}",
                "-- Review _report.md / _changes.csv first. Run in MySQL Workbench on EACH laptop's database.",
                "SET SQL_SAFE_UPDATES = 0;", "START TRANSACTION;", ""]
        tail = ["", "COMMIT;", "SET SQL_SAFE_UPDATES = 1;"]
        base.with_suffix(".sql").write_text("\n".join(head + self.sql + tail) + "\n", encoding="utf-8")
        with open(str(base) + "_changes.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["ticker", "field", "old", "new", "reason"])
            w.writerows(self.changes)
        rep = [f"# {self.title}", "", f"Database read: {self.ctx.db_label}", ""]
        if self.warn:
            rep += ["## Needs your attention", ""] + [f"- {w}" for w in self.warn] + [""]
        rep += self.report
        Path(str(base) + "_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
        print(f"Wrote {base}.sql (+ _report.md, _changes.csv): {sum(1 for s in self.sql if not s.startswith('--') and s.strip())} statements")
        if validate:
            self.validate()
        return base

    def validate(self):
        """EXPLAIN every UPDATE/DELETE/INSERT (MySQL 5.7 checks tables/columns, executes nothing)."""
        bad = 0
        for s in self.sql:
            st = s.strip()
            if not re.match(r"(UPDATE|DELETE|INSERT)\b", st, re.I):
                continue
            st = re.sub(r";\s*--.*$", "", st).rstrip(";")
            try:
                self.ctx.cur.execute("EXPLAIN " + st)
                self.ctx.cur.fetchall()
            except Exception as e:  # noqa: BLE001
                bad += 1
                print(f"  EXPLAIN failed: {e}\n    {st[:200]}")
        print(f"EXPLAIN check: {bad} problem(s)")


def stock_fields(ctx, s, r, args=None):
    """Target values for one Screener row s (r = current stock_universe row or None). Returns (ticker, dict, reasons)."""
    args = args or argparse.Namespace(name=None, short=None, subind=None, group=None, ticker5=None)
    ticker = r["ticker"] if r else s["key"]
    nse_x = ctx.nse.get(s["isin"], {})
    bse_x = ctx.bse.get(s["isin"], {})
    v, why = {}, {}
    v["ticker5"] = args.ticker5 or s["key"]
    v["nse_code"] = s["nse"] or (nse_x.get("symbol") if nse_x else "") or ""
    v["bse_code"] = s["bse"] or (bse_x.get("code") if bse_x else "") or (r or {}).get("bse_code") or ""
    v["isin_code"] = s["isin"] or (r or {}).get("isin_code") or ""
    # names: keep the current name unless it is a placeholder or the company was renamed
    cur_name = (r or {}).get("name") or ""
    exch, complete = exchange_name(bse_x, nse_x)
    placeholder = is_placeholder(r, ticker)
    renamed = bool(cur_name and exch and not placeholder and similar(cur_name, exch) < 0.4
                   and not set(re.findall(r"[a-z0-9]+", strip_ltd(exch).lower())) <= set(re.findall(r"[a-z0-9]+", cur_name.lower())))
    if args.name or ticker in bim.NAME_OVERRIDES:
        v["name"], why["name"] = args.name or bim.NAME_OVERRIDES[ticker], "given" if args.name else "NAME_OVERRIDES"
        renamed = bool(renamed and similar(cur_name, v["name"]) < 0.4)
    elif renamed and not complete:
        v["name"] = full_name(cur_name)
        ctx.name_notes.append((ticker, cur_name, v["name"], f"exchange name '{exch}' differs but is cut short: kept"))
    elif (placeholder or renamed) and exch:
        v["name"] = full_name(exch)
        why["name"] = ("renamed? " if renamed else "") + "from BSE/NSE bhavcopy" + ("" if complete else
                       " - name is cut short by the exchange file, complete it")
        ctx.name_notes.append((ticker, cur_name, v["name"], why["name"]))
    else:
        v["name"] = full_name(cur_name or s["sname"])
    cur_short = (r or {}).get("short_name") or ""
    xl = ctx.excel.get(ticker, (None, None, None))[2]
    if args.short:
        v["short_name"] = args.short
    elif ticker in getattr(bim, "SHORT_OVERRIDES", {}):
        v["short_name"], why["short_name"] = bim.SHORT_OVERRIDES[ticker], "SHORT_OVERRIDES"
    elif cur_short and not placeholder and not renamed:
        v["short_name"] = cur_short
    elif xl:
        v["short_name"], why["short_name"] = xl, "Excel ConsolidatedView name"
    else:
        v["short_name"], why["short_name"] = strip_ltd(v["name"]), "name without Ltd"
    # classification
    cur_sid = (r or {}).get("subindustryid") or 0
    forced = args.subind or (bim.GROUPS[args.group][0] if args.group else None)
    v["subindustryid"], why["subindustryid"] = ctx.classify(ticker, cur_sid, s["industry"], forced)
    cur_cls = (r or {}).get("asset_classid") or 0
    if cur_cls in EQUITY_CLASSES:
        v["asset_classid"], lab = band(s["mcap"])
        why["asset_classid"] = f"{lab}: mcap {s['mcap']:,.0f} Cr" if s["mcap"] else lab
    if s["industry"]:
        v["bse_industry"] = s["industry"][:100]
    if s["price"]:
        v["latest_price"], v["date_latest_price"] = round(s["price"], 3), str(ctx.screener_date)
    if s["mcap"]:
        v["marketcap"] = int(round(s["mcap"]))
    return ticker, v, why


def diff_update(sc, ticker, r, v, why):
    sets = []
    for k, new in v.items():
        old = r.get(k) if r else None
        same = (str(old) == str(new)) if not isinstance(new, (int, float)) else (old is not None and float(old) == float(new))
        if not same:
            sets.append(f"{k} = {q(new)}")
            if k not in ("latest_price", "date_latest_price", "marketcap"):
                sc.changes.append([ticker, k, "" if old is None else old, new, why.get(k, "")])
    if sets:
        sc.add(f"UPDATE stock_universe SET {', '.join(sets)} WHERE ticker = {q(ticker)};")
    return bool(sets)


def insert_stock(sc, ctx, ticker, v, why):
    cols = dict(ticker=ticker, ticker1="", ticker2="", ticker3="", ticker4="", ticker5=v["ticker5"],
                nse_code=v["nse_code"], bse_code=v["bse_code"], isin_code=v["isin_code"], short_name=v["short_name"],
                name=v["name"], asset_classid=v.get("asset_classid", 406040), bse_industry=v.get("bse_industry", ""),
                subindustryid=v["subindustryid"], latest_price=v.get("latest_price", 0),
                date_latest_price=v.get("date_latest_price", str(ctx.screener_date)),
                is_sensex=0, is_nifty50=0, is_niftyjr=0, is_bse100=0, is_nse100=0, is_bse200=0, is_nse200=0,
                is_bse500=0, is_nse500=0, is_fno=0, marketcap=v.get("marketcap", 0), marketcap_rank=0, pe_ttm=0,
                ticker_old="", listing_date=bim.LISTING_DATES.get(ticker, str(ctx.screener_date)))
    sc.add(f"INSERT INTO stock_universe ({', '.join(cols)}) VALUES ({', '.join(q(x) for x in cols.values())});")
    for k in ("name", "short_name", "subindustryid", "asset_classid"):
        sc.changes.append([ticker, k, "(new row)", cols[k], why.get(k, "")])
    if ticker not in bim.LISTING_DATES:
        sc.warn.append(f"{ticker}: new stock_universe row; listing_date set to {ctx.screener_date} (put the real listing "
                       f"date if it listed earlier, or add it to LISTING_DATES) and index flags 0.")


def subindustry_inserts(sc, ctx, used):
    new = [x for x in bim.NEW_SUBINDUSTRIES if x[0] in used and ctx.subind.get(x[0], {}).get("new")]
    if not new:
        return
    sc.comment("New subindustry rows (broker sub-industries with no fitting code yet)")
    for sid, s, i, n in new:
        sc.add(f"INSERT INTO subindustry (subindustryid, sector_name_display, industry_name_display, "
               f"sub_industry_name_display) VALUES ({sid}, {q(s)}, {q(i)}, {q(n)}) ON DUPLICATE KEY UPDATE "
               f"sector_name_display = VALUES(sector_name_display), industry_name_display = VALUES(industry_name_display), "
               f"sub_industry_name_display = VALUES(sub_industry_name_display);")
    sc.add("")
    sc.report += ["## New subindustry codes", "", "| code | sector | industry | sub-industry |", "|---|---|---|---|"]
    sc.report += [f"| {sid} | {s} | {i} | {n} |" for sid, s, i, n in new] + [""]


# ----------------------------------------------------------------------------------------------- ticker change
def ticker_tables(ctx):
    """[(table, pk columns)] for every table with a `ticker` column that holds stock symbols."""
    cur = ctx.cur
    cur.execute("SELECT TABLE_NAME FROM information_schema.COLUMNS WHERE TABLE_SCHEMA = DATABASE() "
                "AND COLUMN_NAME = 'ticker' ORDER BY TABLE_NAME")
    out = []
    for (t,) in cur.fetchall():
        if t in NOT_STOCK_TICKER_TABLES:
            continue
        cur.execute("SELECT COLUMN_NAME FROM information_schema.KEY_COLUMN_USAGE WHERE TABLE_SCHEMA = DATABASE() "
                    "AND TABLE_NAME = %s AND CONSTRAINT_NAME = 'PRIMARY' ORDER BY ORDINAL_POSITION", (t,))
        out.append((t, [r[0] for r in cur.fetchall()]))
    return out


def count(ctx, table, col, val):
    ctx.cur.execute(f"SELECT COUNT(*) FROM {table} WHERE {col} = %s", (val,))
    return ctx.cur.fetchone()[0]


def clash_count(ctx, table, col, pk, old, new):
    others = [c for c in pk if c != col]
    if col not in pk:
        return 0
    if not others:
        return 1 if count(ctx, table, col, new) and count(ctx, table, col, old) else 0
    on = " AND ".join(f"a.{c} = b.{c}" for c in others)
    ctx.cur.execute(f"SELECT COUNT(*) FROM {table} a JOIN {table} b ON {on} WHERE a.{col} = %s AND b.{col} = %s", (old, new))
    return ctx.cur.fetchone()[0]


def rename_sql(sc, ctx, old, new, old5=None, new5=None, name=None, short=None):
    """Move every row of OLD to NEW. old5/new5 = Screener codes (daily_data_s.name) when they differ from the tickers."""
    su_old, su_new = ctx.su.get(old), ctx.su.get(new)
    old5 = old5 or (su_old or {}).get("ticker5") or old
    new5 = new5 or new
    sc.comment(f"==== ticker change {old} -> {new}" + (f"  (Screener code {old5} -> {new5})" if old5 != old else ""))
    rep = [f"### {old} -> {new}", ""]
    # stock_universe
    if su_old and su_new:
        sc.warn.append(f"{old} -> {new}: both tickers have a stock_universe row; the {new} row is kept and updated, "
                       f"the {old} row is deleted after its data moves (check {old}'s classification first).")
        sc.add(f"UPDATE stock_universe n, stock_universe o SET n.subindustryid = IF(n.subindustryid = 0, o.subindustryid, "
               f"n.subindustryid), n.ticker_old = {q(old)} WHERE n.ticker = {q(new)} AND o.ticker = {q(old)};")
        sc.add(f"DELETE FROM stock_universe WHERE ticker = {q(old)};")
    elif su_old:
        sc.add(f"UPDATE stock_universe SET ticker = {q(new)}, ticker_old = {q(old)} WHERE ticker = {q(old)};")
    elif su_new:
        if (su_new.get("ticker_old") or "") != old:
            sc.add(f"UPDATE stock_universe SET ticker_old = {q(old)} WHERE ticker = {q(new)};")
    else:
        sc.warn.append(f"{old} -> {new}: neither ticker is in stock_universe; add it with the `stock` command.")
    sets = [f"ticker5 = {q(new5)}"]
    if not re.fullmatch(r"\d+", new):
        sets.append(f"nse_code = {q(new)}")
    if name:
        sets.append(f"name = {q(name)}")
    if short:
        sets.append(f"short_name = {q(short)}")
    sc.add(f"UPDATE stock_universe SET {', '.join(sets)} WHERE ticker = {q(new)};")
    # tables keyed by ticker
    for table, pk in ticker_tables(ctx):
        n_old = count(ctx, table, "ticker", old)
        if not n_old:
            continue
        clash = clash_count(ctx, table, "ticker", pk, old, new)
        sc.add(f"UPDATE IGNORE {table} SET ticker = {q(new)} WHERE ticker = {q(old)};   -- {n_old} rows"
               + (f", {clash} already under {new}" if clash else ""))
        if clash and table in DERIVED_TABLES:
            sc.add(f"DELETE FROM {table} WHERE ticker = {q(old)};   -- duplicates of rows already under {new}")
        elif clash:
            sc.warn.append(f"{table}: {clash} {old} row(s) clash with {new} rows and stay under {old}; merge by hand.")
        rep.append(f"- {table}: {n_old} rows" + (f" ({clash} clash with {new})" if clash else ""))
    # holdings carry names too
    for table in ("portfolio_holdings", "wealth_details"):
        if count(ctx, table, "ticker", old) or count(ctx, table, "ticker", new):
            sc.add(f"UPDATE {table} a, stock_universe b SET a.name = b.name, a.short_name = b.short_name "
                   f"WHERE a.ticker = b.ticker AND a.ticker = {q(new)};")
    # Screener history
    if old5 != new5:
        for table in SCREENER_NAME_TABLES:
            n_old = count(ctx, table, "name", old5)
            if not n_old:
                continue
            clash = clash_count(ctx, table, "name", ["date", "name"], old5, new5)
            sc.add(f"UPDATE IGNORE {table} SET name = {q(new5)} WHERE name = {q(old5)};   -- {n_old} rows"
                   + (f", {clash} dates already under {new5}" if clash else ""))
            if clash:
                sc.add(f"DELETE FROM {table} WHERE name = {q(old5)};   -- same dates already under {new5}")
            rep.append(f"- {table}.name: {n_old} rows ({old5} -> {new5})")
    for table, col in RAW_PRICE_TABLES:
        n_old = count(ctx, table, col, old)
        if n_old:
            rep.append(f"- {table}: {n_old} rows left under {old} on purpose (raw exchange data; ap_process_stock_returns "
                       f"and split_bonus join the old symbol through stock_universe.ticker_old / ISIN)")
    # files outside MySQL
    files = []
    for pat in (f"FY*Q*/*/FY*_{old}_*.pdf",):
        files += list(REPORTS_DIR.glob(pat))
    files += list(KB_DIR.glob(f"FY*_{old}_*.txt")) if KB_DIR.exists() else []
    rep += ["", f"Outside MySQL (not changed): rename {len(files)} research PDF/extract file(s) named *_{old}_*; ticker "
                f"{old} in AnalystVeiwInsight.xlsx, AnalystViewTracker.xlsx, StockMasterFactors.txt, "
                f"ResultTracker.xlsx and Config/PropertyFileGenerator.xlsx.", ""]
    sc.add(f"SELECT 'left under {old}' AS chk, (SELECT COUNT(*) FROM stock_price_movement_history WHERE ticker = {q(old)}) spmh, "
           f"(SELECT COUNT(*) FROM stock_quarter WHERE ticker = {q(old)}) quarters, "
           f"(SELECT COUNT(*) FROM portfolio_holdings WHERE ticker = {q(old)}) holdings, "
           f"(SELECT COUNT(*) FROM daily_data_s WHERE name = {q(old5)}) screener_rows;")
    sc.add("")
    sc.report += rep


def pending_renames(ctx, tickers):
    """stock_universe rows (in `tickers`) renamed by ap_process_stat_calculation whose old symbol still has rows in the
    tables the procedure does not touch, or whose ticker5/nse_code still show the old symbol."""
    tabs = [t for t, _ in ticker_tables(ctx)]
    out = []
    for t in sorted(tickers):
        r = ctx.su.get(t)
        old = (r or {}).get("ticker_old") or ""
        if not old or old == t or old in ctx.su or re.fullmatch(r"\d+", old) and old == r.get("bse_code"):
            continue
        stale = r["ticker5"] == old or r["nse_code"] == old
        left = stale or count(ctx, "daily_data_s", "name", old) or any(count(ctx, tb, "ticker", old) for tb in tabs)
        if left or stale:
            out.append((old, t))
    return out


# ----------------------------------------------------------------------------------------------- commands
def cmd_cleanup(ctx, args):
    mode = "small" if args.small_only else ("all" if args.all else "main")
    sc = Script(ctx, {"main": "stock_universe cleanup: Screener watchlist stocks with mcap >= 5,000 Cr or broker coverage",
                      "all": "stock_universe cleanup: every Screener watchlist stock",
                      "small": "stock_universe cleanup: Screener watchlist stocks below 5,000 Cr with no broker coverage"}[mode])
    scope, skipped = [], []
    for s in ctx.screener:
        if not s["key"]:
            skipped.append(f"{s['sname']} (ISIN {s['isin']}): Screener shows no NSE/BSE code (delisted/merged?)")
            continue
        r = ctx.su_row_for(s)
        t = r["ticker"] if r else s["key"]
        main = (s["mcap"] or 0) >= SCOPE_MIN_MCAP or ctx.covered(t) or ctx.covered(s["key"])
        if mode == "all" or (mode == "main") == main:
            scope.append((s, r))
    sc.report += [f"Screener file {ctx.screener_file.name}: {len(ctx.screener)} stocks, {len(scope)} in scope "
                  + {"main": f"(mcap >= {SCOPE_MIN_MCAP:,} Cr or broker-covered).", "all": "(all with an NSE/BSE code).",
                     "small": f"(below {SCOPE_MIN_MCAP:,} Cr and not broker-covered; the rest is done by plain `cleanup`)."}[mode], "",
                  "Asset class (AMFI style, rank by Screener mcap: top 100 Large, 101-250 Mid, 251-500 Small, rest Micro). "
                  "Cut-offs this run (Rs Cr): " + ", ".join(f"{lab} >= {f:,.0f}" for f, _, lab in BANDS if f) + ", else Micro Cap.", ""]
    sc.warn += skipped
    # 1. obsolete tickers
    sc.comment("1. ticker1 (MoneyControl), ticker2 (Bloomberg), ticker3 (BloombergQuint), ticker4 (MarketsMojo / old "
               "Screener name) are no longer used: blank them for every row. ticker5 stays (Screener code -> daily_data_s).")
    sc.add("UPDATE stock_universe SET ticker1 = '', ticker2 = '', ticker3 = '', ticker4 = '' "
           "WHERE ticker1 <> '' OR ticker2 <> '' OR ticker3 <> '' OR ticker4 <> '';")
    sc.add("")
    # 2. ticker changes the EOD procedure only half-did
    targets = {}
    for s, r in scope:
        t = r["ticker"] if r else None
        if r and s["nse"] and t != s["nse"] and not re.fullmatch(r"\d+", s["nse"]):
            if s["nse"] in ctx.su:
                sc.warn.append(f"{t}: Screener NSE code is {s['nse']}, which is another stock_universe row "
                               f"(ISIN {ctx.su[s['nse']]['isin_code']}); duplicate rows, merge by hand.")
            else:
                targets[t] = s["nse"]          # e.g. listed on BSE first, now on NSE
    renames = pending_renames(ctx, [r["ticker"] for s, r in scope if r]) + list(targets.items())
    moved = {}
    if renames:
        sc.comment("2. Ticker changes: old-symbol rows still in the tables ap_process_stat_calculation does not move")
        sc.report += ["## Ticker changes carried to all tables", ""]
        for old, new in renames:
            r = ctx.su.get(new) or ctx.su.get(old)
            s = ctx.scr_by_isin.get(r["isin_code"]) if r else None
            new5 = (s or {}).get("key") or new
            t5 = (r or {}).get("ticker5") or ""
            rename_sql(sc, ctx, old, new, old5=t5 if t5 not in ("", new5) else old, new5=new5)
            # the rest of the script sees the new ticker
            if old in ctx.su and new not in ctx.su:
                ctx.su[new] = dict(ctx.su.pop(old), ticker=new)
            moved[old] = new
    # 3. per-stock fields
    sc.comment("3. Codes, names, industry (broker rule), asset class (mcap bands), latest price / mcap per stock")
    used, n_upd, inserts, by_reason = set(), 0, [], collections.Counter()
    isin_owner = {r["isin_code"]: t for t, r in ctx.su.items() if r["isin_code"]}
    for s, r in scope:
        r = ctx.su.get(moved.get(r["ticker"], r["ticker"])) if r else None
        ticker, v, why = stock_fields(ctx, s, r)
        owner = isin_owner.get(v["isin_code"])
        if owner and owner != ticker:
            sc.warn.append(f"{ticker}: ISIN {v['isin_code']} belongs to stock_universe row {owner}; isin_code not changed.")
            v["isin_code"] = (r or {}).get("isin_code") or ""
        used.add(v["subindustryid"])
        if v["subindustryid"] == 0:
            sc.warn.append(f"{ticker} ({s['sname']}, {s['industry']}): {why['subindustryid']}")
        if r is None:
            inserts.append((ticker, v, why))
            continue
        if diff_update(sc, ticker, r, v, why):
            n_upd += 1
        if (r.get("subindustryid") or 0) != v["subindustryid"]:
            by_reason[why["subindustryid"].split(":")[0].split(" (")[0]] += 1
    sc.add("")
    if inserts:
        sc.comment("4. Watchlist stocks missing from stock_universe (REITs/InvITs are not added by the EOD procedure)")
        for ticker, v, why in inserts:
            insert_stock(sc, ctx, ticker, v, why)
            used.add(v["subindustryid"])
        sc.add("")
    sql_body = sc.sql
    sc.sql = []
    subindustry_inserts(sc, ctx, used)
    sc.sql += sql_body
    sc.comment("5. Holdings pick up the new short names / codes (the EOD does this for wealth_details too)")
    sc.add("UPDATE portfolio_holdings a, stock_universe b SET a.short_name = b.short_name, a.subindustryid = "
           "b.subindustryid, a.asset_classid = b.asset_classid WHERE a.ticker = b.ticker;")
    sc.add("UPDATE wealth_details a, stock_universe b SET a.short_name = b.short_name, a.subindustryid = "
           "b.subindustryid, a.asset_classid = b.asset_classid WHERE a.ticker = b.ticker;")
    sc.add("")
    sc.comment("6. Checks after the run")
    sc.add("SELECT asset_classid, COUNT(*), MIN(marketcap), MAX(marketcap) FROM stock_universe WHERE ticker5 <> '' "
           "AND marketcap >= 5000 GROUP BY asset_classid;")
    sc.add("SELECT d.name AS screener_code_without_stock FROM daily_data_s d LEFT JOIN stock_universe s ON s.ticker5 = d.name "
           "WHERE d.date = (SELECT MAX(date) FROM daily_data_s) AND s.ticker IS NULL;")
    sc.report += ["## Summary", "", f"- stock_universe rows updated: {n_upd}", f"- rows inserted: {len(inserts)}",
                  f"- ticker changes carried: {len(renames)}", "- subindustry changes by rule: " +
                  ", ".join(f"{k} {v}" for k, v in by_reason.most_common()), ""]
    industry_section(sc, ctx)
    return sc.write({"main": "stock_universe_cleanup", "all": "stock_universe_cleanup_all",
                     "small": "stock_universe_cleanup_below5k"}[mode], args.validate)


def names_section(sc, ctx):
    if ctx.name_notes:
        sc.report += ["## Names taken from the exchange files (check these)", "", "| ticker | was | now | note |", "|---|---|---|---|"]
        sc.report += [f"| {t} | {a} | {b} | {w} |" for t, a, b, w in ctx.name_notes] + [""]


def industry_section(sc, ctx):
    names_section(sc, ctx)
    rows_ = [c for c in sc.changes if c[1] == "subindustryid"]
    if not rows_:
        return
    sc.report += ["## Industry code changes", "", "| ticker | old | new | why |", "|---|---|---|---|"]
    for t, _, old, new, why in sorted(rows_, key=lambda x: (str(x[3]), x[0])):
        sc.report.append(f"| {t} | {ctx.sub_label(int(old)) if str(old).isdigit() else old} | {ctx.sub_label(int(new))} | {why} |")
    sc.report.append("")


def cmd_stock(ctx, args):
    sc = Script(ctx, "stock_universe: add / update " + ", ".join(args.tickers))
    used = set()
    for t in args.tickers:
        s = ctx.scr_by_key.get(t) or next((x for x in ctx.screener if x["nse"] == t or x["bse"] == t), None)
        r = ctx.su.get(t) or (ctx.su_row_for(s) if s else None)
        if not s:
            sc.warn.append(f"{t}: not in the latest Screener file {ctx.screener_file.name}; add it to the watchlist "
                           f"(or give --name/--short/--subind and fix price/mcap by hand).")
            if not r:
                continue
            s = dict(key=r["ticker5"] or t, nse=r["nse_code"], bse=r["bse_code"], isin=r["isin_code"], sname=r["short_name"],
                     industry=r["bse_industry"], group="", mcap=float(r["marketcap"] or 0) or None, price=None)
        if r and s["nse"] and r["ticker"] != s["nse"] and not re.fullmatch(r"\d+", s["nse"]) and s["nse"] not in ctx.su:
            rename_sql(sc, ctx, r["ticker"], s["nse"], old5=r["ticker5"], new5=s["key"], name=args.name, short=args.short)
            ctx.su[s["nse"]] = dict(ctx.su.pop(r["ticker"]), ticker=s["nse"])
            r = ctx.su[s["nse"]]
        ticker, v, why = stock_fields(ctx, s, r, args)
        used.add(v["subindustryid"])
        if r is None:
            insert_stock(sc, ctx, ticker, v, why)
        elif not diff_update(sc, ticker, r, v, why):
            sc.comment(f"{ticker}: already up to date")
        grp, src = ctx.broker_group(ticker)
        sc.report += [f"### {ticker}", "", f"- name: {v['name']} / short: {v['short_name']}",
                      f"- industry: {ctx.sub_label(v['subindustryid'])} ({why['subindustryid']})",
                      f"- asset class: {v.get('asset_classid')} ({why.get('asset_classid', '')})",
                      f"- broker group: {grp or '-'} {('(' + src + ')') if src else ''}", ""]
        if v["subindustryid"] == 0:
            sc.warn.append(f"{ticker}: {why['subindustryid']}")
    body, sc.sql = sc.sql, []
    subindustry_inserts(sc, ctx, used)
    sc.sql += body
    industry_section(sc, ctx)
    return sc.write("stock_" + "_".join(args.tickers)[:60].replace("&", "and"), args.validate)


def cmd_rename(ctx, args):
    sc = Script(ctx, f"ticker change {args.old} -> {args.new}")
    rename_sql(sc, ctx, args.old, args.new, old5=args.old5, new5=args.new5, name=args.name, short=args.short)
    return sc.write(f"rename_{args.old}_{args.new}".replace("&", "and"), args.validate)


def cmd_check(ctx, args):
    print(f"Database {ctx.db_label}; Screener {ctx.screener_file.name}")
    for s in ctx.screener:
        r = ctx.su_row_for(s)
        if not s["key"]:
            print(f"  no code in Screener: {s['sname']} {s['isin']}")
        elif not r:
            print(f"  missing in stock_universe: {s['key']} {s['sname']}")
        elif r["ticker5"] != s["key"]:
            print(f"  ticker5 {r['ticker5']!r} != Screener code {s['key']} ({r['ticker']})")
        elif (s["mcap"] or 0) >= SCOPE_MIN_MCAP and not r["subindustryid"]:
            print(f"  no industry: {r['ticker']}")
    for old, new in pending_renames(ctx, ctx.su.keys()):
        if new in {(ctx.su_row_for(s) or {}).get("ticker") for s in ctx.screener}:
            print(f"  ticker change not carried to all tables: {old} -> {new}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate", action="store_true", help="EXPLAIN every generated statement (read-only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("cleanup")
    pc.add_argument("--all", action="store_true", help="every watchlist stock, whatever its mcap")
    pc.add_argument("--small-only", action="store_true", help="only stocks below 5,000 Cr with no broker coverage")
    p = sub.add_parser("stock")
    p.add_argument("tickers", nargs="+")
    p.add_argument("--name"); p.add_argument("--short"); p.add_argument("--ticker5")
    p.add_argument("--subind", type=int); p.add_argument("--group", choices=sorted(bim.GROUPS))
    p = sub.add_parser("rename")
    p.add_argument("old"); p.add_argument("new")
    p.add_argument("--name"); p.add_argument("--short")
    p.add_argument("--old5", help="old Screener code if it differs from the old ticker")
    p.add_argument("--new5", help="new Screener code if it differs from the new ticker")
    sub.add_parser("check")
    args = ap.parse_args()
    ctx = Ctx(need_sources=True)
    {"cleanup": cmd_cleanup, "stock": cmd_stock, "rename": cmd_rename, "check": cmd_check}[args.cmd](ctx, args)


if __name__ == "__main__":
    main()
