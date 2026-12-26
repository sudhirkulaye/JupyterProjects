"""Run fill_additional_data.py for several stocks at a time.

Usage:
    python parallel_fill.py DATA.json SOURCE_DIR OUTPUT_DIR [--workers 4]

Each stock gets its own LibreOffice profile, because LibreOffice cannot share one between processes.
Exits with status 1 if any stock failed.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FILLER = Path(__file__).with_name("fill_additional_data.py")


def fill(ticker, args):
    with tempfile.TemporaryDirectory(prefix="lo_") as profile:
        return subprocess.run(
            [sys.executable, str(FILLER), str(args.data), str(args.source), str(args.output), "--only", ticker],
            env={**os.environ, "HOME": profile}, capture_output=True, text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tickers = list(json.loads(args.data.read_text(encoding="utf-8")))
    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        for ticker, result in zip(tickers, pool.map(lambda t: fill(t, args), tickers)):
            print(result.stdout.strip() or ticker, flush=True)
            if result.returncode:
                failed.append(ticker)
                print(result.stderr.strip()[-500:], file=sys.stderr)
    if failed:
        sys.exit("Failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
