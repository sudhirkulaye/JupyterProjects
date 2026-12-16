"""Weekly step 3 - Process Yahoo Consensus on the site (Admin > Process Yahoo Consensus), on this laptop and/or the
other one, without opening the browser.

The Java site does the work: it reads that laptop's own WeeklyConsensus folder, computes the weekly scores, idea lists,
industry groups, scoreboard and broker views, and loads them into that laptop's database. So copy the week's files
to the other laptop first (4_Copy_YahooConsensus_To_Other_Laptop.bat).

Asks for the site user id and password every run (they are never saved), shows each laptop's inputs and database,
offers "Compare only" (changes nothing), then asks before "Process and update database".

    python process_yahoo_consensus.py                 asks which laptop(s)
    python process_yahoo_consensus.py --where other   only the other laptop (used by the copy utility)
"""
import argparse
import getpass
import os
import re
import socket
import sys
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from weekly_lib import config as C

PAGE = "/admin/processyahooconsensus"
LAPTOPS = ("HPSpectre", "redmibook15")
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


def this_laptop():
    return os.environ.get("COMPUTERNAME") or socket.gethostname()


def other_laptop():
    me = this_laptop().lower()
    return next((x for x in LAPTOPS if x.lower() != me), LAPTOPS[1])


def newest_local_week():
    weeks = sorted(p.name[:8] for p in C.CONSENSUS_DIR.glob("*_YahooConsensus.csv") if re.match(r"\d{8}_", p.name))
    return weeks[-1] if weeks else None


# ----------------------------------------------------------------------------- one laptop's site
class Site:
    def __init__(self, name, base):
        self.name, self.base, self.http = name, base.rstrip("/"), None

    def reachable(self):
        try:
            requests.get(self.base + "/userlogin", timeout=10)
            return True
        except requests.RequestException:
            return False

    def login(self, user, password):
        http = requests.Session()
        http.post(self.base + "/userlogin", data={"username": user, "password": password}, timeout=30)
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
        r = self.http.post(self.base + PAGE, data={"mode": mode}, timeout=1800)
        r.raise_for_status()
        return BeautifulSoup(r.text, "html.parser")


def text(el):
    return " ".join(el.get_text(" ", strip=True).split())


def show_status(page):
    """Prints the Inputs and Database tables; returns the latest weekly file name the site sees."""
    tables = page.select("table.yc-table")
    latest = None
    if len(tables) >= 2:
        log("  Inputs:")
        for tr in tables[0].find_all("tr"):
            cells = [text(td) for td in tr.find_all("td")]
            if cells:
                log(f"    {cells[0]:<24} {cells[-1]}")
                m = re.search(r"latest (\d{8})_YahooConsensus", cells[-1])
                if m:
                    latest = m.group(1)
        log("  Database now:")
        for tr in tables[1].find_all("tr"):
            cells = [text(td) for td in tr.find_all("td")]
            if cells:
                log(f"    {cells[0]:<24} {cells[-1]}")
    else:
        log("  (could not read the page - is this the right site version?)")
    return latest


def show_result(page):
    """Prints the run's messages, steps, comparison and notes. Returns True if the run reported no error."""
    ok = True
    for div in page.select("div.alert"):
        log(f"  >> {text(div)}")
        if "alert-danger" in div.get("class", []):
            ok = False
    lists = page.select("ul.yc-list")
    if lists:
        log("  Steps:")
        for li in lists[0].find_all("li"):
            log(f"    - {text(li)}")
    tables = page.select("table.yc-table")
    if len(tables) >= 3:
        log("  Comparison (table: this run / database / identical / only run / only db / result):")
        for tr in tables[2].find_all("tr")[1:]:
            c = [text(td) for td in tr.find_all("td")]
            if len(c) >= 8:
                log(f"    {c[0]:<28} {c[1]:>8} {c[2]:>8} {c[3]:>8} {c[4]:>7} {c[5]:>7}  {c[7]}"
                    + (f"   [{c[6][:120]}]" if c[6] and c[7] != "match" else ""))
    if len(lists) >= 2:
        log("  Notes:")
        for li in lists[-1].find_all("li"):
            log(f"    - {text(li)}")
    return ok


def process(site, local_week):
    log("")
    log("=" * 78)
    log(f"{site.name}  ({site.base})")
    log("=" * 78)
    site_week = show_status(site.get())
    if local_week and site_week and site_week < local_week:
        log(f"\n  {site.name} only has weeks up to {site_week}; this laptop has {local_week}.")
        log("  Copy the files first (4_Copy_YahooConsensus_To_Other_Laptop.bat), then run this again.")
        if not ask(f"  Process {site.name} anyway with what it has?", default="n"):
            return False
    if ask(f"\nRun 'Compare only' on {site.name} first (changes nothing, ~20 s)?"):
        log("  Comparing ...")
        show_result(site.post("compare"))
    if not ask(f"\nProcess and UPDATE the database on {site.name} now?", default="n"):
        log(f"  {site.name}: database not changed.")
        return False
    log("  Processing ...")
    ok = show_result(site.post("process"))
    log("")
    show_status(site.get())
    log(f"\n  {site.name}: {'processed' if ok else 'FAILED - nothing was written, see above'}.")
    return ok


def main(argv=None):
    global _log_file
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--where", choices=("this", "other", "both"), help="which laptop(s); asked when left out")
    args = ap.parse_args(argv)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _log_file = open(LOG_DIR / f"process_{datetime.now():%Y%m%d_%H%M%S}.log", "w", encoding="utf-8")
    me, peer = this_laptop(), other_laptop()
    local_week = newest_local_week()
    log(f"Process Yahoo Consensus - this laptop {me}, newest week here {local_week or 'none'}")

    where = args.where
    if not where:
        log(f"\n  1 = this laptop ({me})\n  2 = other laptop ({peer})\n  3 = both (this one first)")
        choice = input("Which laptop? [3] ").strip() or "3"
        where = {"1": "this", "2": "other"}.get(choice, "both")
    sites = []
    if where in ("this", "both"):
        sites.append(Site(me, "http://localhost"))
    if where in ("other", "both"):
        sites.append(Site(peer, f"http://{peer}"))

    live = []
    for s in sites:
        if s.reachable():
            live.append(s)
        else:
            log(f"\n  {s.name}: the site {s.base} is not running / not reachable - skipped. Start it and run this again.")
    if not live:
        return 1

    user = input("\nSite user id: ").strip()
    password = getpass.getpass(f"Password for {user}: ")
    results = {}
    for s in live:
        if not s.login(user, password):
            log(f"\n  {s.name}: login failed (wrong user id / password, or not an admin) - skipped.")
            results[s.name] = False
            continue
        results[s.name] = process(s, local_week)
    password = None

    log("\nSummary:")
    for s in sites:
        log(f"  {s.name:<12} {'processed' if results.get(s.name) else 'NOT processed'}")
    if not results.get(peer) and where != "other":
        log(f"\n  Remember: {peer} also needs processing (choose 2 or 3 next time).")
    log(f"\nLog saved in {_log_file.name}")
    _log_file.close()
    return 0 if all(results.get(s.name) for s in sites) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(1)
