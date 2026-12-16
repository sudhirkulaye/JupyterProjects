"""Weekly step 3 - copy the Yahoo consensus files to the other laptop (HPSpectre <-> redmibook15), so that
4_Process_Yahoo_consensus.bat gives the same result on both laptops.

Files (every one is listed with what happened to it, also when it is already the same):
  Inputs of Process Yahoo Consensus on the site:
    YahooConsensus\\WeeklyConsensus\\yyyymmdd_YahooConsensus.csv and YahooConsensusHistory.csv
    QuarterResultsScreenerExcels\\DBInsert\\AnalystViewTracker.xlsx  (broker views)
    11Property\\website\\watchlists.properties                       (watchlists)
  Also kept in step:
    YahooConsensus\\*.bat, YahooFinanceTickers.csv, Logs\\download_*.log, Logs\\TickerChanges.csv
    JupyterProjects\\YahooFinance code (*.py, *.bat)
(The site also uses each laptop's own NSE prices / index values, which come from that laptop's EOD.)

Only new or changed files are copied (hash-checked, through a temporary file). A file that is newer on the other
laptop is NOT overwritten. A file that is replaced there is first backed up to its YahooConsensus\\Old\\FromOtherLaptop_<time>.

    python copy_to_other_laptop.py            copy
    python copy_to_other_laptop.py --dry-run  only show what would be copied
"""
import argparse
import hashlib
import os
import shutil
import socket
import sys
from datetime import datetime
from pathlib import Path

from weekly_lib import config as C

MYDOCS = Path(r"C:\MyDocuments")
CODE_DIR = Path(__file__).resolve().parent
LAPTOPS = ("HPSpectre", "redmibook15")


def this_laptop():
    return os.environ.get("COMPUTERNAME") or socket.gethostname()


def other_laptop():
    me = this_laptop().lower()
    return next((x for x in LAPTOPS if x.lower() != me), LAPTOPS[1])


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def file_groups():
    weekly = sorted(p for p in C.CONSENSUS_DIR.glob("*_YahooConsensus.csv") if p.name[:8].isdigit())
    groups = [
        ("Inputs of Process Yahoo Consensus", weekly + [C.HISTORY_FILE, C.ANALYST_TRACKER_XLSX, C.WATCHLISTS_FILE]),
        ("YahooConsensus folder", sorted(C.YC_DIR.glob("*.bat")) + [C.TICKERS_FILE]
         + sorted(C.LOG_DIR.glob("download_*.log")) + [C.LOG_DIR / "TickerChanges.csv"]),
        ("YahooFinance code", sorted(p for p in CODE_DIR.rglob("*")
                                     if p.suffix.lower() in (".py", ".bat") and "__pycache__" not in p.parts)),
    ]
    return [(title, [p for p in files if p.is_file()]) for title, files in groups]


def backup_rel(path):
    """Short path for the backup copy (keeps it under Windows' 260-character path limit)."""
    p = path.resolve()
    try:
        return p.relative_to(C.YC_DIR)
    except ValueError:
        return p.relative_to(MYDOCS / "03Business")


def peer_path(path, peer):
    return Path(rf"\\{peer}\MyDocuments") / Path(path).resolve().relative_to(MYDOCS)


def short_name(path):
    p = path.resolve()
    for base in (C.YC_DIR, CODE_DIR):
        try:
            return str(p.relative_to(base))
        except ValueError:
            pass
    return p.name


def copy_one(src, dst, backup, dry_run):
    """Returns (status, is_problem)."""
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size and sha(dst) == sha(src):
            return "same", False
        if dst.stat().st_mtime > src.stat().st_mtime + 2:
            return "NOT copied - newer on the other laptop, check which one is right", True
    replacing = dst.exists()
    if dry_run:
        return ("would replace" if replacing else "would copy (new)"), False
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if replacing:
            keep = backup / backup_rel(src)
            keep.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, keep)
        tmp = dst.with_name(dst.name + ".yctmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except OSError as e:
        return f"PROBLEM {e}", True
    if sha(dst) != sha(src):
        return "PROBLEM hash differs after copy", True
    return ("copied (replaced, old one backed up)" if replacing else "copied (new)"), False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="only show what would be copied")
    args = ap.parse_args(argv)

    peer = other_laptop()
    peer_yc = peer_path(C.YC_DIR, peer)
    print(f"Copy Yahoo consensus files from {this_laptop()} to {peer}{' (dry run)' if args.dry_run else ''}")
    if not peer_yc.exists():
        print(f"\n{peer_yc} is not reachable (laptop off, or MyDocuments not shared). Nothing copied.")
        return 1

    backup = peer_yc / "Old" / f"FromOtherLaptop_{datetime.now():%Y%m%d_%H%M%S}"
    counts, problems = {}, 0
    for title, files in file_groups():
        print(f"\n{title}:")
        for src in files:
            status, bad = copy_one(src, peer_path(src, peer), backup, args.dry_run)
            when = datetime.fromtimestamp(src.stat().st_mtime)
            print(f"  {short_name(src):<44} {when:%d-%b-%Y %H:%M}  {status}")
            key = status.split(" -")[0].split(" (")[0]
            counts[key] = counts.get(key, 0) + 1
            problems += bad

    print("\n" + ", ".join(f"{n} {k}" for k, n in counts.items()))
    if backup.exists():
        print(f"Replaced files were backed up on {peer} in {backup}")
    if problems:
        print(f"\n{problems} file(s) need a look (see above).")
        return 1
    if not args.dry_run:
        print(f"\nBoth laptops now have the same files. Next: 4_Process_Yahoo_consensus.bat on each laptop.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(1)
