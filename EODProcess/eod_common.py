"""Shared helpers for the three EOD programs (config, log file, MySQL, admin site, status tables)."""
import configparser
import datetime as dt
import getpass
import re
import sys
import traceback
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "DataBaseAccess"))
import db_config  # noqa: E402  shared MySQL credentials (DataBaseAccess/db_config.ini)

CONFIG_FILE = HERE / "eod_config.ini"  # site admin login only
LOG_DIR = Path(r"C:\temp\EODProcess")  # outside 03Business, which is copied between laptops

DAILY = Path(r"C:\MyDocuments\03Business\03DailyData")
NSE_DIR = DAILY / "NseData"
BSE_DIR = DAILY / "BseData"
MF_DIR = DAILY / "MutualFunds"
SCREENER_DIR = DAILY / "ScreenerDaily"
INDEX_DIR = DAILY / "IndexData"
MOSL_DIR = DAILY / "MOSLTransactions"
RESULT_TRACKER = Path(r"C:\MyDocuments\03Business\05ResearchAndAnalysis\StockInvestments"
                      r"\QuarterResultsScreenerExcels\DBInsert\ResultTracker.xlsx")

INDEX_TICKERS = ("NIFTY", "BSEMidCap", "BSESmallCap")
PRICE_TABLES = (  # label, table
    ("NSE bhav", "nse_price_history"),
    ("BSE bhav", "bse_price_history"),
    ("MF NAV", "mutual_fund_nav_history"),
    ("Screener", "daily_data_s"),
)

_log_file = None


# ----------------------------------------------------------------------------- console + log file
def start_log(name):
    global _log_file
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _log_file = open(LOG_DIR / f"{name}_{dt.datetime.now():%Y%m%d_%H%M%S}.log", "w", encoding="utf-8")


def log(msg=""):
    print(msg)
    if _log_file:
        _log_file.write(msg + "\n")
        _log_file.flush()


def prompt(question):
    ans = input(question + " ").strip()
    if _log_file:
        _log_file.write(f"{question} {ans}\n")
    return ans


def ask(question, default="y"):
    """Yes/no prompt. Enter = default."""
    hint = "[Y/n]" if default == "y" else "[y/N]"
    if not sys.stdin.isatty():
        # Not typed at a keyboard (piped / scheduled): never take "Enter = yes" for a database change.
        log(f"{question} {hint} -> no (input is not from a keyboard)")
        return False
    while True:
        ans = prompt(f"{question} {hint}").lower()
        if not ans:
            return default == "y"
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False


def heading(text):
    log("")
    log("=" * 72)
    log(text)
    log("=" * 72)


def run(main, name):
    """Run a program's main(), keep errors visible and always save the log.
    Exits with code 1 when main() failed (sys.exit("message"), an error or Ctrl+C), so a bat can see it."""
    start_log(name)
    code = 0
    try:
        main()
    except KeyboardInterrupt:
        log("\nStopped.")
        code = 1
    except SystemExit as e:
        if e.code not in (None, 0):
            log(f"\n{e.code}")
            code = e.code if isinstance(e.code, int) else 1
    except Exception as e:
        log("\nERROR: " + "".join(traceback.format_exception(type(e), e, e.__traceback__)))
        code = 1
    finally:
        if _log_file:
            log(f"\nLog saved in {_log_file.name}")
            _log_file.close()
    if code:
        sys.exit(code)


# ----------------------------------------------------------------------------- config + MySQL
def load_config():
    if not CONFIG_FILE.exists():
        sys.exit(f"Missing {CONFIG_FILE}. See README.md for what goes in it.")
    cfg = configparser.ConfigParser()
    cfg.read(CONFIG_FILE)
    return cfg


def db_connect(cfg=None):
    return db_config.get_connection(autocommit=True)


def query(conn, sql, args=None):
    with conn.cursor() as cur:
        cur.execute(sql, args)
        return cur.fetchall()


def eod_date(conn):
    """Latest trading date in the database (NSE bhav)."""
    return query(conn, "SELECT MAX(date) FROM nse_price_history")[0][0]


def index_dates(conn):
    return {t: query(conn, "SELECT MAX(date) FROM index_valuation WHERE ticker = %s", (t,))[0][0]
            for t in INDEX_TICKERS}


def mark(d, expected):
    return "OK" if d == expected else f"<-- not {expected}"


def show_data_status(conn, expected=None, with_index=True):
    """Latest and previous date with row counts per table. Returns True if all are at `expected`."""
    log(f"{'Data':<12} {'Latest date':<12} {'Rows':>7}    {'Prev date':<12} {'Rows':>7}")
    all_ok = True
    for label, table in PRICE_TABLES:
        rows = query(conn, f"SELECT date, COUNT(1) FROM {table} WHERE date IN "
                           f"(SELECT * FROM (SELECT DISTINCT date FROM {table} ORDER BY date DESC LIMIT 2) x) "
                           f"GROUP BY date ORDER BY date DESC")
        latest = rows[0] if rows else (None, 0)
        prev = rows[1] if len(rows) > 1 else (None, 0)
        line = f"{label:<12} {str(latest[0]):<12} {latest[1]:>7}    {str(prev[0]):<12} {prev[1]:>7}"
        if expected:
            # MF NAVs come for weekends/holidays too, so MF may be ahead of the trading date
            ok = latest[0] == expected or (table == "mutual_fund_nav_history" and latest[0] and latest[0] > expected)
            all_ok &= bool(ok)
            line += "    " + ("OK" if ok else f"<-- not {expected}")
        log(line)
    if with_index:
        for t, d in index_dates(conn).items():
            line = f"{t:<12} {str(d):<12}"
            if expected:
                all_ok &= d == expected
                line = f"{line:<56}    {mark(d, expected)}"
            log(line)
    return all_ok


# ----------------------------------------------------------------------------- admin site

def csrf_headers(http):
    """The site checks a CSRF token on every POST (since 2026-12-19): send back its XSRF-TOKEN cookie."""
    token = http.cookies.get("XSRF-TOKEN")
    return {"X-XSRF-TOKEN": token} if token else {}


class Site:
    """The local Java site does the file parsing and index maths; we drive its admin forms."""

    def __init__(self, cfg):
        s = cfg["site"]
        self.base = s.get("url", "http://localhost").rstrip("/")
        self.username = s.get("username", "").strip()
        self.password = s.get("password", "").strip()
        self.http = None

    def login(self):
        if self.http:
            return
        try:
            requests.get(self.base + "/userlogin", timeout=10)
        except requests.RequestException:
            sys.exit(f"The site {self.base} is not running. Start it and run this again.")
        if not self.username:
            self.username = prompt("Admin username:")
        if not self.password:
            self.password = getpass.getpass(f"Password for {self.username}: ")
        http = requests.Session()
        http.get(self.base + "/userlogin", timeout=30)  # gives the CSRF cookie the sign-in POST must send back
        http.post(self.base + "/userlogin", data={"username": self.username, "password": self.password},
                  headers=csrf_headers(http), timeout=30)
        r = http.get(self.base + "/admin/eodprocs", timeout=60)
        if r.status_code != 200 or "/admin/eodprocs" not in r.url:
            sys.exit("Site login failed (check username/password in eod_config.ini; user must be an admin).")
        self.http = http

    def post(self, path, fields=None, files=None, timeout=1800):
        """POST a multipart form like the admin pages do; returns the page's message text."""
        self.login()
        parts = {k: (None, v) for k, v in (fields or {}).items()}
        parts.update(files or {})
        r = self.http.post(self.base + path, files=parts, headers=csrf_headers(self.http), timeout=timeout)
        r.raise_for_status()
        if r.headers.get("Content-Type", "").startswith("text/plain"):
            return r.text.strip()
        msgs = re.findall(r"<h4[^>]*>(.*?)</h4>", r.text, re.S)
        return " | ".join(m.strip() for m in msgs if m.strip()) or f"(HTTP {r.status_code}, no message)"
