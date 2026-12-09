"""python debug.py FY27Q2_TCS_AMBIT [metric,...]  - show parsed tables, row classes and the extracted row."""
import sys
from config import REPORTS_DIR
from pdftext import pages
from report import scan, extract
from sheetmap import to_row
import tables, metrics

name = sys.argv[1]
only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
q = name[:6]
rf = next(r for r in scan([q])[0] if r.name[:-4] == name)
pg = pages(rf.path)
for t in tables.parse_tables(pg):
    rows = [(r.label, metrics.classify(r.label)[0], r.values) for r in t.rows]
    rows = [r for r in rows if r[1] and (not only or r[1] in only)]
    if rows:
        print(f"-- p{t.page+1} L{t.line} unit={t.unit} years={[y.label for y in t.years]} ctx={t.context[:120]!r}")
        for r in rows:
            print("   ", r)
rec = extract(rf)
print(rec.front, rec.notes, rec.src)
print({k: v for k, v in to_row(rec, True).items() if v is not None})
