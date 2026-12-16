"""Weekly step 3 - copy the 4 inputs of Process Yahoo Consensus to the other laptop (HPSpectre <-> redmibook15), so
that 4_Process_Yahoo_consensus.bat gives the same result on both laptops:

  1. Weekly consensus files   YahooConsensus\\WeeklyConsensus\\yyyymmdd_YahooConsensus.csv (new or changed ones)
  2. History file             YahooConsensus\\WeeklyConsensus\\YahooConsensusHistory.csv
  3. Broker reports           QuarterResultsScreenerExcels\\DBInsert\\AnalystViewTracker.xlsx
  4. Watchlists               11Property\\website\\watchlists.properties

Each is listed with what happened, also when it is already the same. Only new or changed files are copied
(hash-checked, through a temporary file). A file that is newer on the other laptop is NOT overwritten. A file that is
replaced there is first backed up to its YahooConsensus\\Old\\FromOtherLaptop_<time>.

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


def backup_rel(path):
    """Short path for the backup copy (keeps it under Windows' 260-character path limit)."""
    p = path.resolve()
    try:
        return p.relative_to(C.YC_DIR)
    except ValueError:
        return p.relative_to(MYDOCS / "03Business")


def peer_path(path, peer):
    return Path(rf"\\{peer}\MyDocuments") / Path(path).resolve().relative_to(MYDOCS)


def copy_one(src, dst, backup, dry_run):
    """'same', 'copied', 'replaced', 'newer there' or 'PROBLEM ...'."""
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size and sha(dst) == sha(src):
            return "same"
        if dst.stat().st_mtime > src.stat().st_mtime + 2:
            return "newer there"
    replacing = dst.exists()
    if dry_run:
        return "would replace" if replacing else "would copy"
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
        return f"PROBLEM {e}"
    return "replaced" if replacing else "copied"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="only show what would be copied")
    args = ap.parse_args(argv)

    peer = other_laptop()
    peer_yc = peer_path(C.YC_DIR, peer)
    print(f"Copy the Process Yahoo Consensus inputs from {this_laptop()} to {peer}"
          f"{' (dry run)' if args.dry_run else ''}\n")
    if not peer_yc.exists():
        print(f"{peer_yc} is not reachable (laptop off, or MyDocuments not shared). Nothing copied.")
        return 1

    backup = peer_yc / "Old" / f"FromOtherLaptop_{datetime.now():%Y%m%d_%H%M%S}"
    problems = []

    def run(src):
        status = copy_one(src, peer_path(src, peer), backup, args.dry_run)
        if status in ("copied", "replaced") and sha(peer_path(src, peer)) != sha(src):
            status = "PROBLEM hash differs after copy"
        if status == "newer there" or status.startswith("PROBLEM"):
            problems.append(f"{src.name}: {status}")
        return status

    # 1. weekly consensus files: one line for the folder
    weekly = sorted(p for p in C.CONSENSUS_DIR.glob("*_YahooConsensus.csv") if p.name[:8].isdigit())
    results = {p.name: run(p) for p in weekly}
    changed = [f"{n} ({s})" for n, s in results.items() if s != "same"]
    latest = weekly[-1].name if weekly else "none"
    line = f"{len(weekly)} files, latest {latest}: " + ("all same" if not changed else
                                                         f"{len(weekly) - len(changed)} same, " + ", ".join(changed))
    print(f"  {'Weekly consensus files':<24} {line}")

    # 2-4. single files
    for label, f in (("History file", C.HISTORY_FILE), ("Broker reports", C.ANALYST_TRACKER_XLSX),
                     ("Watchlists", C.WATCHLISTS_FILE)):
        if not f.exists():
            print(f"  {label:<24} {f.name} - missing on this laptop")
            problems.append(f"{f.name}: missing on this laptop")
            continue
        status = run(f)
        print(f"  {label:<24} {f.name}, updated {datetime.fromtimestamp(f.stat().st_mtime):%d-%b-%Y %H:%M}: {status}")

    if backup.exists():
        print(f"\nReplaced files were backed up on {peer} in {backup}")
    if problems:
        print("\nNeeds a look:")
        for p in problems:
            print(f"  {p}" + ("  (the other laptop's copy is newer: check which one is right)"
                              if p.endswith("newer there") else ""))
        return 1
    if not args.dry_run:
        print(f"\nBoth laptops have the same inputs. Next: 4_Process_Yahoo_consensus.bat on each laptop.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(1)
