"""Fwd Multiple: sheet vs code, for the AI pass. python work/fwd_compare.py <run> <quarter prefix> [--dump]
--dump prints the valuation snippets of every row where the two disagree or either is blank / has no number."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RUNS_DIR


def norm(x):
    return re.sub(r"[\s’'.]", "", str(x or "")).lower()


def core(x):
    """(multiple, year) of a Fwd Multiple text, e.g. '25x FY28E P/E' -> ('25', '28')."""
    m = re.search(r"(\d+(?:\.\d+)?)\s?x", str(x or ""))
    y = re.search(r"(?:FY|CY|['’\-])(\d\d)", str(x or ""))
    return (m.group(1) if m else None, y.group(1) if y else None)


def needs_look(s, p):
    if not re.search(r"\d", str(s or "")):
        return True
    return core(s) != core(p)


def main():
    run, q = sys.argv[1], sys.argv[2]
    recs = [r for r in json.load(open(RUNS_DIR / run / "matched.json", encoding="utf-8"))
            if str(r["sheet"]["Quarter"]).startswith(q)]
    c = Counter()
    for r in recs:
        s, p = r["sheet"].get("Fwd Multiple") or "", r["pdf"].get("Fwd Multiple") or ""
        c["same" if norm(s) == norm(p) else "sheet blank" if not s else "code blank" if not p else "differ"] += 1
    print(len(recs), dict(c))
    if "--dump" in sys.argv:
        from val_snippets import snippets
        for r in recs:
            s, p = r["sheet"].get("Fwd Multiple") or "", r["pdf"].get("Fwd Multiple") or ""
            if needs_look(s, p):
                print(f"## {r['row']} {r['file']} | sheet: {s} | code: {p}")
                for x in snippets(r["path"]):
                    print("   ", x)


if __name__ == "__main__":
    main()
