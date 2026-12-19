"""Weekly step 4 - Process Yahoo Consensus: the web page Admin > Process Yahoo Consensus, from a bat instead of the
browser (like the EOD bats in 03DailyData). The Java site does all the work; this only logs in, shows what the page
shows, and presses its buttons.

Asks for the site user id and password every run (they are never saved). Shows "Database now" (records in each
table), offers "Compare only" (changes nothing), then asks before "Process and update database" and shows the
result and the database tables again.

    python process_yahoo_consensus.py                       the site on this laptop (http://localhost)
    python process_yahoo_consensus.py --url http://host     another address
"""
import argparse
import getpass
import sys
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

PAGE = "/admin/processyahooconsensus"
LOG_DIR = Path(r"C:\temp\YahooConsensus")     # outside 03Business, which is copied between laptops
_log_file = None


def log(msg=""):
    print(msg, flush=True)
    if _log_file:
        _log_file.write(msg + "\n")
        _log_file.flush()


def ask(question, default="y"):
    hint = "[Y/n]" if default == "y" else "[y/N]"
    if not sys.stdin.isatty():
        log(f"{question} {hint} -> no (input is not from a keyboard)")
        return False
    while True:
        ans = input(f"{question} {hint} ").strip().lower()
        if _log_file:
            _log_file.write(f"{question} {hint} {ans}\n")
        if not ans:
            return default == "y"
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False


def csrf_headers(http):
    """The site checks a CSRF token on every POST (since 2026-12-19): send back its XSRF-TOKEN cookie."""
    token = http.cookies.get("XSRF-TOKEN")
    return {"X-XSRF-TOKEN": token} if token else {}


class Site:
    def __init__(self, base):
        self.base, self.http = base.rstrip("/"), None

    def reachable(self):
        try:
            requests.get(self.base + "/userlogin", timeout=10)
            return True
        except requests.RequestException:
            return False

    def login(self, user, password):
        http = requests.Session()
        http.get(self.base + "/userlogin", timeout=30)  # gives the CSRF cookie the sign-in POST must send back
        http.post(self.base + "/userlogin", data={"username": user, "password": password},
                  headers=csrf_headers(http), timeout=30)
        r = http.get(self.base + PAGE, timeout=60)
        if r.status_code != 200 or PAGE not in r.url:
            return False
        self.http = http
        return True

    def get(self):
        r = self.http.get(self.base + PAGE, timeout=120)
        r.raise_for_status()
        return BeautifulSoup(r.text, "html.parser")

    def post(self, mode):
        r = self.http.post(self.base + PAGE, data={"mode": mode}, headers=csrf_headers(self.http), timeout=1800)
        r.raise_for_status()
        return BeautifulSoup(r.text, "html.parser")


def text(el):
    return " ".join(el.get_text(" ", strip=True).split())


def table_rows(table):
    return [[text(td) for td in tr.find_all("td")] for tr in table.find_all("tr") if tr.find_all("td")]


def show_database(page, title):
    """The page's "Database now" table: records in each table."""
    tables = page.select("table.yc-table")
    if len(tables) < 2:
        log("  (could not read the page - is this the right site version?)")
        return
    log(f"\n{title}:")
    for c in table_rows(tables[1]):
        log(f"  {c[0]:<24} {c[-1]}")


def show_result(page):
    """The run's outcome message, and for Compare only the tables that differ. True if no error."""
    ok = True
    for div in page.select("div.alert"):
        log(f"  >> {text(div)}")
        if "alert-danger" in div.get("class", []):
            ok = False
    tables = page.select("table.yc-table")
    if len(tables) >= 3:
        differ = [c[0] for c in table_rows(tables[2]) if len(c) >= 8 and c[7] == "differs"]
        if differ:
            log(f"  Tables that differ: {', '.join(differ)}")
    return ok


def process(site):
    show_database(site.get(), "Database now")
    if ask("\nRun 'Compare only' first (changes nothing, ~20 s)?"):
        log("  Comparing ...")
        show_result(site.post("compare"))
    if not ask("\nProcess and UPDATE the database now?", default="n"):
        log("  Database not changed.")
        return False
    log("  Processing ...")
    ok = show_result(site.post("process"))
    show_database(site.get(), "Database after processing")
    log(f"\n{'Processed.' if ok else 'FAILED - nothing was written, see above.'}")
    return ok


def main(argv=None):
    global _log_file
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost", help="the site (default http://localhost)")
    args = ap.parse_args(argv)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _log_file = open(LOG_DIR / f"process_{datetime.now():%Y%m%d_%H%M%S}.log", "w", encoding="utf-8")
    try:
        log(f"Process Yahoo Consensus ({args.url})")
        site = Site(args.url)
        if not site.reachable():
            log(f"\nThe site {site.base} is not running. Start it and run this again.")
            return 1
        user = input("\nSite user id: ").strip()
        password = getpass.getpass(f"Password for {user}: ")
        logged_in = site.login(user, password)
        password = None
        if not logged_in:
            log("\nLogin failed (wrong user id / password, or not an admin). Database not changed.")
            return 1
        return 0 if process(site) else 1
    finally:
        log(f"\nLog saved in {_log_file.name}")
        _log_file.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(1)
