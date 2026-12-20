"""Tickers, industry folders, sector folders and file names.

- stock_universe (MySQL, cached to work/stock_universe.csv) gives NSE ticker, short name, name, BSE industry.
- aliases.json maps broker codes (MOSL/AMBIT Bloomberg codes such as MSIL, SHOP, KKC) to NSE tickers;
  `run.py learn-aliases` builds it from the PDFs already filed under FYyyQn folders.
- Industry folder of a ticker = its group in AnalystVeiwInsight.xlsx ConsolidatedView (col B), mapped to a report
  folder through stock_universe_tool/broker_industry_map.FOLDER_TO_GROUP; else the folder it was filed in last
  (latest quarter first, same rule as QuarterlyReportOrganizer). See classified_folder().
"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from config import (ALIASES_JSON, COMPANY_DIR, GROUP_MAP_DIR, INSIGHT_XLSX, MACRO_DIR, PROPERTY_XLSX, QUARTER_LOOKBACK, SEASON_SHARE, SECTOR_DIR,
                    SECTOR_MAP_JSON, UNIVERSE_CSV, WORK)
import rules

QDIR = re.compile(r"^FY(\d{2})Q([1-4])$")
STOP = {"ltd", "limited", "the", "india", "co", "company", "corp", "corporation", "industries", "inds", "and", "of"}


# ---------------------------------------------------------------- quarters and folders
def quarters():
    """FYyyQn folders, newest first."""
    qs = [p.name for p in COMPANY_DIR.iterdir() if p.is_dir() and QDIR.match(p.name)]
    return sorted(qs, key=lambda q: (int(q[2:4]), int(q[5])), reverse=True)


def quarter_key(q):
    return int(q[2:4]), int(q[5])


@lru_cache(maxsize=1)
def ticker_folders():
    """{ticker: [(quarter, industry folder), ...] newest first} from the filed company reports."""
    out = defaultdict(list)
    pat = re.compile(r"^FY\d{2}Q[1-4]_(.+?)_([A-Z]+)(?:_\d+)?\.pdf$", re.I)
    for q in quarters()[:QUARTER_LOOKBACK]:
        for ind in (COMPANY_DIR / q).iterdir():
            if not ind.is_dir() or ind.name.lower() == "temp":
                continue
            for f in ind.glob("*.pdf"):
                m = pat.match(f.name)
                if m and (q, ind.name) not in out[m.group(1).upper()]:
                    out[m.group(1).upper()].append((q, ind.name))
    return out


def ticker_quarter(ticker):
    """Newest FYyyQn folder holding a report of this ticker (its latest results quarter), or None."""
    hits = ticker_folders().get(ticker.upper())
    return max((q for q, _ in hits), key=quarter_key) if hits else None


@lru_cache(maxsize=1)
def season_quarter():
    """Results quarter most companies are in: the newest FYyyQn folder holding reports for at least
    SEASON_SHARE of the tickers of the folder before it (early in a result season the new folder has few)."""
    qs = quarters()
    counts = {q: len({t for t, hits in ticker_folders().items() if any(h[0] == q for h in hits)}) for q in qs[:3]}
    for new, old in zip(qs, qs[1:]):
        if counts.get(old) and counts.get(new, 0) >= SEASON_SHARE * counts[old]:
            return new
    return qs[0]


def report_quarter(ticker, result_quarter=None):
    """Quarter folder for a company report (Sudhir, 15 Dec 2026):
    - a results report goes to its results quarter (FY27Q3_TICKER_BROKER.pdf, folder created if new);
    - any other report goes to the ticker's latest results quarter, i.e. FY27Q2 while its Q3 result is awaited
      (FY27Q2_TICKER_BROKER_n.pdf) and FY27Q3 once its Q3 result report is filed;
    - a ticker never filed, or not filed for more than a quarter, follows season_quarter()."""
    if result_quarter:
        return result_quarter, "results quarter"
    season = season_quarter()
    tq = ticker_quarter(ticker)
    sk = quarter_key(season)
    prev = (sk[0], sk[1] - 1) if sk[1] > 1 else (sk[0] - 1, 4)
    if tq and quarter_key(tq) >= prev:
        return tq, "latest quarter with this ticker's reports"
    return season, "season quarter (ticker not filed recently)"


def industry_folder(ticker):
    hits = ticker_folders().get(ticker.upper())
    return hits[0][1] if hits else None


# Groups with no folder in broker_industry_map.FOLDER_TO_GROUP: the folder Sudhir chose for them (13 Dec 2026).
# Since 20 Dec 2026 every ConsolidatedView group (col B) has its own folder there (Textiles, LightElectricals, RoadEPC...).
GROUP_FOLDER_EXTRA = {
    "PACKAGING & PLASTICS": "CoreIndustries-OtherChemicals",
}


@lru_cache(maxsize=1)
def all_folders():
    """{industry folder: number of company PDFs in it} over all FYyyQn folders."""
    out = Counter()
    for q in quarters():
        for ind in (COMPANY_DIR / q).iterdir():
            if ind.is_dir() and ind.name.lower() != "temp":
                out[ind.name] += sum(1 for _ in ind.glob("*.pdf"))
    return out


@lru_cache(maxsize=1)
def group_folders():
    """{broker group: [existing folders]} from broker_industry_map.FOLDER_TO_GROUP (+ GROUP_FOLDER_EXTRA)."""
    out = defaultdict(list)
    try:
        if str(GROUP_MAP_DIR) not in sys.path:
            sys.path.append(str(GROUP_MAP_DIR))
        import broker_industry_map as bim
        f2g = dict(bim.FOLDER_TO_GROUP)
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: broker_industry_map not readable ({e}); using last-filed folders only")
        f2g = {}
    have = all_folders()
    for folder, grp in f2g.items():
        out[grp.upper()].append(folder)      # a group's own folder is used even before it exists (created on save)
    for grp, folder in GROUP_FOLDER_EXTRA.items():
        if not out.get(grp):
            out[grp].append(folder)
    for grp in out:
        out[grp].sort(key=lambda f: -have.get(f, 0))
    return out


@lru_cache(maxsize=1)
def ticker_groups():
    """{ticker: broker group} from AnalystVeiwInsight.xlsx ConsolidatedView (A industry, B group, C stock, D ticker)."""
    out = {}
    try:
        import openpyxl
        wb = openpyxl.load_workbook(INSIGHT_XLSX, read_only=True, data_only=True)
        ws = wb["ConsolidatedView"]
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: cannot read {INSIGHT_XLSX.name} ({e}); using last-filed folders only")
        return out
    sub = None
    for r in ws.iter_rows(min_row=2, max_col=4, values_only=True):
        a, b, stock, tick = (str(x).strip() if x is not None else "" for x in r)
        if b and not tick:
            sub = b
        if tick and sub:
            out[tick.upper()] = sub.upper()
    wb.close()
    return out


def classified_folder(ticker):
    """(folder, group) from Sudhir's classification; folder None when the group has no folder (or no group)."""
    grp = ticker_groups().get(ticker.upper())
    if not grp:
        return None, None
    folders = group_folders().get(grp) or []
    if not folders:
        return None, grp
    last = industry_folder(ticker)
    return (last if last in folders else folders[0]), grp


def suggest_industry(ticker):
    """For a ticker never filed before: the folder most used by tickers of the same BSE industry."""
    u = universe()
    row = u.get(ticker.upper())
    if not row or not row.get("bse_industry"):
        return None, ""
    peers = [t for t, r in u.items() if r.get("bse_industry") == row["bse_industry"] and t != ticker.upper()]
    votes = Counter(industry_folder(t) for t in peers if industry_folder(t))
    if not votes:
        return None, row["bse_industry"]
    return votes.most_common(1)[0][0], row["bse_industry"]


def next_name(folder: Path, base: str):
    """base.pdf, else base_{max+1}.pdf (Sudhir's _n rule). Never an existing name."""
    folder = Path(folder)
    if not folder.exists():
        return folder / f"{base}.pdf"
    rx = re.compile(re.escape(base) + r"(?:_(\d+))?\.pdf$", re.I)
    nums = [int(m.group(1) or 0) for f in folder.iterdir() if (m := rx.fullmatch(f.name))]
    if not nums:
        return folder / f"{base}.pdf"
    return folder / f"{base}_{max(nums) + 1}.pdf"


def existing_versions(folder: Path, base: str):
    folder = Path(folder)
    if not folder.exists():
        return []
    rx = re.compile(re.escape(base) + r"(?:_\d+)?\.pdf$", re.I)
    return sorted(f for f in folder.iterdir() if rx.fullmatch(f.name))


# ---------------------------------------------------------------- stock universe
def refresh_universe():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "DataBaseAccess"))
    import db_config
    conn = db_config.get_connection()
    cur = conn.cursor()
    cur.execute("SELECT ticker, ticker_old, nse_code, short_name, name, bse_industry, marketcap FROM stock_universe")
    rows = cur.fetchall()
    conn.close()
    WORK.mkdir(exist_ok=True)
    with open(UNIVERSE_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ticker", "ticker_old", "nse_code", "short_name", "name", "bse_industry", "marketcap"])
        w.writerows(rows)
    universe.cache_clear()
    return len(rows)


@lru_cache(maxsize=1)
def universe():
    if not UNIVERSE_CSV.exists():
        try:
            refresh_universe()
        except Exception as e:
            print(f"stock_universe not available ({e}); name lookup limited to filed tickers", file=sys.stderr)
            return {}
    with open(UNIVERSE_CSV, encoding="utf-8") as fh:
        return {r["ticker"].upper(): r for r in csv.DictReader(fh)}


def norm(name):
    name = name.lower().replace("&amp;", "&").replace("&", " and ")
    words = re.findall(r"[a-z0-9]+", name)
    return " ".join(w for w in words if w not in STOP)


@lru_cache(maxsize=1)
def name_index():
    idx = defaultdict(set)
    for t, r in universe().items():
        for n in (r.get("short_name") or "", r.get("name") or ""):
            if n.strip():
                idx[norm(n)].add(t)
    return idx


def by_name(name):
    """Tickers whose name matches `name` ('DCB Bank', 'GE Shipping', 'Tata Tech'). Filed tickers ranked first."""
    key = norm(name)
    if not key:
        return []
    idx = name_index()
    hits = set(idx.get(key, set()))
    if not hits:  # 'Tata Tech' -> 'tata technologies', 'GE Shipping' -> 'great eastern shipping' (via alias), prefix match
        for k, ts in idx.items():
            if k.startswith(key + " ") or k == key or (len(key) > 5 and k.startswith(key)):
                hits |= ts
    filed = ticker_folders()
    u = universe()
    return sorted(hits, key=lambda t: (t not in filed, not t.isalpha(), -float(u.get(t, {}).get("marketcap") or 0)))


# ---------------------------------------------------------------- broker code aliases
@lru_cache(maxsize=1)
def aliases():
    if ALIASES_JSON.exists():
        return json.loads(ALIASES_JSON.read_text(encoding="utf-8"))
    return {"MOSL": {}, "AMBIT": {}, "NAME": {}}


def save_aliases(a):
    WORK.mkdir(exist_ok=True)
    ALIASES_JSON.write_text(json.dumps(a, indent=1, sort_keys=True), encoding="utf-8")
    aliases.cache_clear()


def resolve(broker, code=None, name=None):
    """(ticker, how) for a broker code and/or company name; (None, reason) if unknown."""
    a = aliases()
    u = universe()
    filed = ticker_folders()
    if code:
        c = code.upper()
        if c in a.get(broker, {}):
            return a[broker][c], f"alias {broker}:{c}"
        for other in ("MOSL", "AMBIT"):
            if c in a.get(other, {}):
                return a[other][c], f"alias {other}:{c}"
        if c in filed or c in u:
            return c, "code is the NSE ticker"
        old = [t for t, r in u.items() if (r.get("ticker_old") or "").upper() == c]
        if old:
            return old[0], "old ticker"
    if name:
        n = norm(name)
        if n in a.get("NAME", {}):
            return a["NAME"][n], "name alias"
        hits = by_name(name)
        if len(hits) == 1 or (hits and hits[0] in filed and (len(hits) == 1 or hits[1] not in filed)):
            return hits[0], f"name match ({len(hits)} candidates)"
        if hits:
            return None, "ambiguous name: " + ", ".join(hits[:5])
    return None, "unknown code/name"


def learn_aliases(verbose=True):
    """Read page 1-2 of every filed company PDF (latest quarters) and record its Bloomberg code -> ticker."""
    import pdfkit
    votes = {"MOSL": defaultdict(Counter), "AMBIT": defaultdict(Counter)}
    pat = re.compile(r"^FY\d{2}Q[1-4]_(.+?)_(MOSL|AMBIT)(?:_\d+)?\.pdf$", re.I)
    files = []
    for q in quarters()[:4]:
        files += [f for f in (COMPANY_DIR / q).rglob("*.pdf") if pat.match(f.name)]
    for i, f in enumerate(files):
        m = pat.match(f.name)
        ticker, broker = m.group(1).upper(), m.group(2).upper()
        t = pdfkit.first_text(f, pages=3 if broker == "AMBIT" else 1)
        if broker == "MOSL":
            codes = re.findall(r"Bloomberg\s+([A-Z0-9&]+)\s+IN\b", t)[:1]
        else:
            codes = [c[0] for c in re.findall(r"\(([A-Z0-9&]+) IN,\s*" + rules.RATING + r"\)", t)[:1]]
        for c in codes:
            votes[broker][c][ticker] += 1
        if verbose and i % 250 == 0:
            print(f"  {i}/{len(files)}", file=sys.stderr)
    a = aliases()
    a = {"MOSL": dict(a.get("MOSL", {})), "AMBIT": dict(a.get("AMBIT", {})), "NAME": dict(a.get("NAME", {}))}
    for broker, codes in votes.items():
        for c, cnt in codes.items():
            t, n = cnt.most_common(1)[0]
            if c != t:
                a[broker][c] = t
    save_aliases(a)
    return {b: len(v) for b, v in a.items()}


# ---------------------------------------------------------------- sector folders
@lru_cache(maxsize=1)
def sector_map():
    """{report name: Sector subfolder or 'MacroEconomy'} from PropertyFileGenerator.xlsx [FolderStructure]."""
    if SECTOR_MAP_JSON.exists() and SECTOR_MAP_JSON.stat().st_mtime >= PROPERTY_XLSX.stat().st_mtime:
        return json.loads(SECTOR_MAP_JSON.read_text(encoding="utf-8"))
    import openpyxl
    wb = openpyxl.load_workbook(PROPERTY_XLSX, read_only=True, data_only=True)
    ws = wb["FolderStructure"]
    m = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        key, path, folder = (row + (None, None, None))[:3]
        if not key or not folder:
            continue
        if folder == "MacroEconomy" or "\\Sector\\" in str(path).replace("\\\\", "\\"):
            m[str(key).strip()] = str(folder).strip()
    wb.close()
    WORK.mkdir(exist_ok=True)
    SECTOR_MAP_JSON.write_text(json.dumps(m, indent=1, sort_keys=True), encoding="utf-8")
    return m


def sector_folder(name):
    """Sector subfolder for a compact report name ('Oil&Gas' -> 'Oil&Gas', 'Healthcare' -> 'Pharma')."""
    m = sector_map()
    if name in m:
        return m[name]
    low = {k.lower(): v for k, v in m.items()}
    if name.lower() in low:
        return low[name.lower()]
    if name in rules.SECTOR_FOLDER_EXTRA:
        return rules.SECTOR_FOLDER_EXTRA[name]
    if (SECTOR_DIR / name).is_dir():
        return name
    for k, v in sorted(low.items(), key=lambda kv: -len(kv[0])):  # 'ConsumerLiquor' -> 'Consumer'
        if len(k) >= 4 and name.lower().startswith(k):
            return v
    return None


def dest_dir(kind, folder=None, quarter=None):
    if kind == "company":
        return COMPANY_DIR / quarter / folder
    if kind == "macro":
        return Path(folder) if folder else MACRO_DIR
    return SECTOR_DIR / folder
