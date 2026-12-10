"""Sort held (not verified) rows by whether the sheet already agrees with the PDF on the doubted fields."""
import json, re, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import _same, _cast, RUNS_DIR

FIELD = re.compile(r"(Rev\.? Y\d|EBIT Y\d|EPS Y\d|EBITDA% Y\d|ROCE% Y\d|EV/EBIT Y\d|\bPrice\b|\bTarget\b|\bReco\b|Mcap|PAT \(EBIT Y\d\)|date)")
NAME = {"Mcap": "Mcap (Cr)", "date": "Date"}


def fields_of(issue):
    out = []
    for m in FIELD.findall(issue):
        m = re.sub(r"PAT \((EBIT Y\d)\)", r"\1", m)
        out.append(NAME.get(m, m))
    if m := re.match(r"Mcap/Price", issue):
        out += ["Price"]
    return out or ["?"]


def review(run, quarter="FY27Q2"):
    recs = json.load(open(RUNS_DIR / run / "matched.json", encoding="utf-8"))
    res = []
    for r in recs:
        if r["status"] == "OK" or not str(r["sheet"]["Quarter"]).startswith(quarter):
            continue
        state = {}
        for issue in r["issues"]:
            for f in fields_of(issue):
                a, b = r["pdf"].get(f), r["sheet"].get(f)
                if f == "?":
                    s = "unknown"
                elif b in (None, ""):
                    s = "sheet-blank" if a in (None, "") else "fill"
                elif a in (None, ""):
                    s = "sheet-only"
                else:
                    s = "agree" if _same(f, _cast(f, a), _cast(f, b)) else "differ"
                state.setdefault(f, (s, a, b, issue))
        res.append((r, state))
    return res


if __name__ == "__main__":
    res = review(sys.argv[1], *[a for a in sys.argv[2:3] if a.startswith("FY")])
    c = Counter()
    for r, st in res:
        kinds = {s for s, *_ in st.values()}
        k = "clear" if kinds <= {"agree", "sheet-only"} and not any("differs from" in x[3] for x in st.values()) else "look"
        c[k] += 1
        if k == "look" or "-v" in sys.argv:
            print(r["row"], r["file"], {f: (s, a, b) for f, (s, a, b, i) in st.items() if s not in ("agree",)}, [i[:70] for i in r["issues"] if "differs" in i])
    print(c)
