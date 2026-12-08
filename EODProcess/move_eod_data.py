"""
EOD Daily Data Mover
- Works on the 03DailyData folder given as the first argument. RunMoveEODData.bat (kept in 03DailyData)
  passes its own folder, so it also works from \\redmibook15\MyDocuments\...
  Default: C:\MyDocuments\03Business\03DailyData
- Scans ALL zip files in that folder
- Copies recognised EOD files to their destination folders (no overwrite)
"""

import zipfile
import os
import re
import shutil
import sys
import tempfile

# The 03DailyData folder: first argument, else the usual local one
BASE_DIR = os.path.abspath(sys.argv[1].strip('"')) if len(sys.argv) > 1 else r"C:\MyDocuments\03Business\03DailyData"

DEST_FOLDERS = {
    "BSENav":     os.path.join(BASE_DIR, "BseData"),
    "NSENav":     os.path.join(BASE_DIR, "NseData"),
    "Screener":   os.path.join(BASE_DIR, "ScreenerDaily"),
    "MutualFund": os.path.join(BASE_DIR, "MutualFunds"),
    "IndexData":  os.path.join(BASE_DIR, "IndexData"),
    "MOSL":       os.path.join(BASE_DIR, "MOSLTransactions"),
}


def classify_file(filename):
    """Return destination key for a recognised EOD file, else None."""
    if re.search(r"BhavCopy_BSE_CM", filename, re.IGNORECASE):
        return "BSENav"
    if re.search(r"BhavCopy_NSE_CM", filename, re.IGNORECASE):
        return "NSENav"
    if re.search(r"ScreenerDaily", filename, re.IGNORECASE):
        return "Screener"
    if re.search(r"MutualFund", filename, re.IGNORECASE):
        return "MutualFund"
    if re.search(r"BSEMidCap|BSESmallCap|BSELargeCap|BSEIndex", filename, re.IGNORECASE):
        return "IndexData"
    if re.search(r"CashPositions|TradeSummary", filename, re.IGNORECASE):
        return "MOSL"
    return None


def copy_file(filename, src_path, copied, skipped):
    key = classify_file(filename)
    dest_path = os.path.join(DEST_FOLDERS[key], filename)
    if os.path.exists(dest_path):
        print(f"  SKIP (exists): {filename}")
        skipped.append(filename)
    else:
        shutil.copy2(src_path, dest_path)
        print(f"  COPIED       : {filename}  ->  {key}")
        copied.append(filename)


def move_eod_data():
    # Ensure all destination folders exist
    for folder in DEST_FOLDERS.values():
        os.makedirs(folder, exist_ok=True)

    copied, skipped = [], []

    # Find all zip files in the 03DailyData folder
    zips = [f for f in os.listdir(BASE_DIR) if f.lower().endswith(".zip")]
    if not zips:
        print("No zip files found.")
        return

    for zip_name in zips:
        zip_path = os.path.join(BASE_DIR, zip_name)

        # Peek inside — does this zip contain any recognised EOD files?
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [os.path.basename(e.filename) for e in zf.infolist()
                       if not e.is_dir() and classify_file(os.path.basename(e.filename))]

        if not members:
            print(f"Skipping {zip_name} — no recognised EOD files inside.")
            continue

        print(f"\nProcessing {zip_name}  ({len(members)} EOD file(s) found)")
        with zipfile.ZipFile(zip_path, "r") as zf:
            with tempfile.TemporaryDirectory() as tmpdir:
                zf.extractall(tmpdir)
                for root, _, files in os.walk(tmpdir):
                    for filename in files:
                        if classify_file(filename):
                            copy_file(filename, os.path.join(root, filename), copied, skipped)

    print("\n=== Summary ===")
    print(f"Copied  : {len(copied)}")
    for f in copied:  print(f"  + {f}")
    print(f"Skipped : {len(skipped)}  (already exist)")
    for f in skipped: print(f"  - {f}")


if __name__ == "__main__":
    move_eod_data()
