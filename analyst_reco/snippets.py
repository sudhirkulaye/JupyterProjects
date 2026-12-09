"""Short text evidence for the AI review: the valuation / target-price sentence and the analyst lines of a report.

    python snippets.py <run id> [status ...]       one block per report of new_rows.csv with that status
"""
import csv
import re
import sys

from config import RUNS_DIR
from pdftext import pages

VAL_RE = re.compile(r"[^.]*?(?:\bTP\b|target price|price target|valu(?:e|ing|ation)|SoTP|DCF)[^.]*?\d+(?:\.\d+)?\s?x\b[^.]*\.?"
                    r"|[^.]*?(?:\bTP\b|target price)[^.]*?(?:SoTP|SOTP|DCF|sum[- ]of)[^.]*\.?", re.I)


def valuation_sentences(pgs, n=2):
    text = re.sub(r"\s+", " ", " ".join(pgs[:6]))
    out = []
    for m in VAL_RE.finditer(text):
        s = m.group(0).strip()
        if 20 < len(s) < 400 and s not in out:
            out.append(s)
        if len(out) >= n:
            break
    return out


def main():
    run, statuses = sys.argv[1], set(sys.argv[2:]) or {"OK"}
    for r in csv.DictReader(open(RUNS_DIR / run / "new_rows.csv", encoding="utf-8-sig")):
        if r["status"] not in statuses:
            continue
        pgs = pages(r["path"])
        print(f"## {r['file']} | fwd={r['Fwd Multiple']!r} | analysts={r['Analysts Name']!r}")
        for s in valuation_sentences(pgs):
            print("   >", s[:300])


if __name__ == "__main__":
    main()
