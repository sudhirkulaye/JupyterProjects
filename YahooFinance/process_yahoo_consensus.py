"""Weekly step 3 - Process Yahoo Consensus on this laptop's site (same as Admin > Process Yahoo Consensus in the
browser). Run it on each laptop.

The Java site does the work: it reads this laptop's WeeklyConsensus folder, AnalystViewTracker.xlsx and
watchlists.properties, computes the weekly scores, idea lists, industry groups, scoreboard and broker views, and loads
them into this laptop's database. First it checks those files are the same as on the other laptop, so both laptops
get the same result (if not, run 4_Copy_YahooConsensus_To_Other_Laptop.bat on the laptop with the newer files).

Asks for the site user id and password every run (they are never saved), shows the inputs and database,
offers "Compare only" (changes nothing), then asks before "Process and update database".

    python process_yahoo_consensus.py
"""
import argparse
import getpass
import hashlib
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


# ----------------------------------------------------------------------------- same inputs on both laptops
MYDOCS = Path(r"C:\MyDocuments")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def peer_path(path, peer):
    return Path(rf"\\{peer}\MyDocuments") / Path(path).resolve().relative_to(MYDOCS)


def input_files():
    """Every file the site reads for Process Yahoo Consensus (the database tables aside)."""
    weekly = [p for p in C.CONSENSUS_DIR.glob("*_YahooConsensus.csv") if p.name[:8].isdigit()]
    return sorted(weekly) + [C.HISTORY_FILE, C.ANALYST_TRACKER_XLSX, C.WATCHLISTS_FILE]


def check_inputs_match_other_laptop(peer):
    """True when every input file here is the same as on the other laptop (or it cannot be reached and the user
    goes on). Lists the differences otherwise."""
    if not peer_path(C.CONSENSUS_DIR, peer).exists():
        log(f"\n  {peer} is not reachable, so I cannot check that both laptops have the same input files.")
        return ask("  Process anyway?", default="n")
    here = {p.name: p for p in input_files() if p.exists()}
    there_weekly = {p.name: p for p in peer_path(C.CONSENSUS_DIR, peer).glob("*_YahooConsensus.csv")
                    if p.name[:8].isdigit()}
    diffs = []
    for name in sorted(set(there_weekly) - set(here)):
        diffs.append(f"{name:<34} only on {peer}")
    for name, p in here.items():
        q = peer_path(p, peer)
        if not q.exists():
            diffs.append(f"{name:<34} only on this laptop")
        elif q.stat().st_size != p.stat().st_size or sha(q) != sha(p):
            newer = "this laptop" if p.stat().st_mtime >= q.stat().st_mtime else peer
            diffs.append(f"{name:<34} differs, newer on {newer}")
    if not diffs:
        log(f"\n  Input files are the same as on {peer} ({len(here)} files checked).")
        return True
    log(f"\n  These input files are NOT the same as on {peer}:")
    for d in diffs:
        log(f"    {d}")
    log(f"  Run 4_Copy_YahooConsensus_To_Other_Laptop.bat on the laptop with the newer files first,")
    log("  so both laptops process the same data.")
    return ask("  Process anyway with the files on this laptop?", default="n")


def process(site):
    log("")
    show_status(site.get())
    if ask("\nRun 'Compare only' first (changes nothing, ~20 s)?"):
        log("  Comparing ...")
        show_result(site.post("compare"))
    if not ask("\nProcess and UPDATE the database now?", default="n"):
        log("  Database not changed.")
        return False
    log("  Processing ...")
    ok = show_result(site.post("process"))
    log("")
    show_status(site.get())
    log(f"\n{'Processed.' if ok else 'FAILED - nothing was written, see above.'}")
    return ok


def main(argv=None):
    global _log_file
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost", help="this laptop's site (default http://localhost)")
    args = ap.parse_args(argv)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _log_file = open(LOG_DIR / f"process_{datetime.now():%Y%m%d_%H%M%S}.log", "w", encoding="utf-8")
    try:
        me, peer = this_laptop(), other_laptop()
        log(f"Process Yahoo Consensus on {me} - newest week here {newest_local_week() or 'none'}")
        if not check_inputs_match_other_laptop(peer):
            log("Stopped: database not changed.")
            return 1
        site = Site(me, args.url)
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
        ok = process(site)
        if ok:
            log(f"\nRemember: {peer} needs the same week processed too (copy the files there first if they "
                "changed, then run 3_Process_Yahoo_consensus.bat on it).")
        return 0 if ok else 1
    finally:
        log(f"\nLog saved in {_log_file.name}")
        _log_file.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(1)