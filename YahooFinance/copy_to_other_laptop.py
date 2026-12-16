"""Copy this week's Yahoo consensus files to the other laptop (HPSpectre <-> redmibook15), so that
3_Process_Yahoo_consensus.bat on each laptop processes the same data.

Copied (new or changed only, hash-checked, through a temporary file):
  YahooConsensus\\*.bat, YahooFinanceTickers.csv
  YahooConsensus\\WeeklyConsensus\\yyyymmdd_YahooConsensus.csv and YahooConsensusHistory.csv
  YahooConsensus\\Logs\\download_*.log and TickerChanges.csv
  JupyterProjects\\YahooFinance code (*.py, *.bat), so the other laptop runs the same programs
  QuarterResultsScreenerExcels\\DBInsert\\AnalystViewTracker.xlsx and 11Property\\website\\watchlists.properties
    (the site's other two inputs to Process Yahoo Consensus: broker views and watchlists)
So both laptops process the same data. (The site also uses each laptop's own NSE prices / index values, which come
from that laptop's EOD.)
A file that is newer on the other laptop is NOT overwritten (listed instead). A file that is replaced there is first
backed up to its YahooConsensus\\Old\\FromOtherLaptop_<time> folder.

    python copy_to_other_laptop.py            copy
    python copy_to_other_laptop.py --dry-run  only list what would be copied
"""
import argparse
import hashlib
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

from weekly_lib import config as C
import process_yahoo_consensus as P

MYDOCS = Path(r"C:\MyDocuments")
CODE_DIR = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def files_to_copy():
    yc = C.YC_DIR
    out = list(yc.glob("*.bat")) + [C.TICKERS_FILE]
    out += [p for p in C.CONSENSUS_DIR.glob("*_YahooConsensus.csv") if p.name[:8].isdigit()]
    out += [C.HISTORY_FILE]
    out += list(C.LOG_DIR.glob("download_*.log")) + [C.LOG_DIR / "TickerChanges.csv"]
    out += [p for p in CODE_DIR.rglob("*") if p.suffix.lower() in (".py", ".bat") and "__pycache__" not in p.parts]
    out += [C.ANALYST_TRACKER_XLSX, C.WATCHLISTS_FILE]     # the site's other two inputs (broker views, watchlists)
    return [p for p in out if p.is_file()]


def backup_rel(path):
    """Short path for the backup copy (keeps the backup under Windows' 260-character path limit)."""
    p = path.resolve()
    try:
        return p.relative_to(C.YC_DIR)
    except ValueError:
        return p.relative_to(MYDOCS / "03Business")


def peer_path(path, peer):
    rel = path.resolve().relative_to(MYDOCS)
    return Path(rf"\\{peer}\MyDocuments") / rel


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="only list what would be copied")
    args = ap.parse_args(argv)

    peer = P.other_laptop()
    peer_yc = peer_path(C.YC_DIR, peer)
    print(f"Copy Yahoo consensus files from {P.this_laptop()} to {peer}{' (dry run)' if args.dry_run else ''}")
    if not peer_yc.exists():
        print(f"\n{peer_yc} is not reachable (laptop off, or MyDocuments not shared). Nothing copied.")
        return 1

    backup = peer_yc / "Old" / f"FromOtherLaptop_{datetime.now():%Y%m%d_%H%M%S}"
    copied, same, newer_there, problems = [], 0, [], []
    for src in files_to_copy():
        dst = peer_path(src, peer)
        rel = src.resolve().relative_to(MYDOCS)
        if dst.exists():
            if dst.stat().st_size == src.stat().st_size and sha(dst) == sha(src):
                same += 1
                continue
            if dst.stat().st_mtime > src.stat().st_mtime + 2:
                newer_there.append(str(rel))
                continue
        if args.dry_run:
            copied.append(f"{'replace' if dst.exists() else 'new    '} {rel}")
            continue
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                keep = backup / backup_rel(src)
                keep.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst, keep)
            tmp = dst.with_name(dst.name + ".yctmp")
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            if sha(dst) != sha(src):
                problems.append(f"hash mismatch after copy: {dst}")
            else:
                copied.append(f"{'replaced' if (backup / backup_rel(src)).exists() else 'new     '} {rel}")
        except OSError as e:
            problems.append(f"{rel}: {e}")

    for line in copied:
        print(f"  {line}")
    print(f"\n{len(copied)} file(s) {'to copy' if args.dry_run else 'copied'}, {same} already the same.")
    if backup.exists():
        print(f"Replaced files were backed up on {peer} in {backup}")
    if newer_there:
        print(f"\nNOT copied, newer on {peer} (check which one is right):")
        for r in newer_there:
            print(f"  {r}")
    for p in problems:
        print(f"PROBLEM {p}")

    if args.dry_run or problems:
        return 1 if problems else 0
    print(f"\nNext: run 3_Process_Yahoo_consensus.bat on {peer} (and on this laptop if not done yet).")
    return 1 if newer_there else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(1)
