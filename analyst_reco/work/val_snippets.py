"""Valuation sentences per report, for an AI pass on Fwd Multiple.

python work/val_snippets.py <run> <quarter prefix> [--all]   (default: only rows whose Fwd Multiple has no number)
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdftext import pages
from fields import MULT_RE, TP_RE, SOTP_RE
from config import RUNS_DIR

SECTION = re.compile(r"(Valuation and view|Valuation & view|Where do we go from here\??|Valuation and recommendation)", re.I)


def snippets(path, limit=5):
    p = pages(path)
    out = []
    for pg in p[:6] + p[-6:]:
        t = re.sub(r"\s+", " ", pg)
        for m in SECTION.finditer(t):
            out.append("§ " + t[m.start():m.start() + 420])
    t = re.sub(r"\s+", " ", " ".join(p[:3]))
    for s in re.split(r"(?<!\d)\.\s+", t):
        if len(s) < 450 and (MULT_RE.search(s) or (TP_RE.search(s) and (SOTP_RE.search(s) or "DCF" in s))):
            out.append("· " + s)
    seen, res = set(), []
    for s in out:
        if s[:60] not in seen:
            seen.add(s[:60])
            res.append(s.strip()[:340])
    return res[:limit + 2]


def main():
    run, q = sys.argv[1], sys.argv[2]
    show_all = "--all" in sys.argv
    recs = json.load(open(RUNS_DIR / run / "matched.json", encoding="utf-8"))
    for r in recs:
        if not str(r["sheet"]["Quarter"]).startswith(q):
            continue
        cur = r["sheet"].get("Fwd Multiple")
        if not show_all and cur not in (None, "") and re.search(r"\d", str(cur)):
            continue
        print(f"## {r['row']} {r['file']} | now: {cur} | code: {r['pdf'].get('Fwd Multiple')}")
        for s in snippets(r["path"]):
            print("   ", s)


if __name__ == "__main__":
    main()
