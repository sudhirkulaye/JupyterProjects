"""Extract every report in parallel and match reports to existing sheet rows."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

from report import extract, scan
from sheetmap import to_row, y3_present


def _one(rf):
    try:
        rec = extract(rf)
        return rf, rec, to_row(rec, with_y3=True), y3_present(rec), None
    except Exception as e:                     # a parser bug must not stop the run: the report becomes an exception
        return rf, None, None, False, f"{type(e).__name__}: {e}"


def extract_all(files, workers=6):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_one, files, chunksize=8))


def _d(v):
    if isinstance(v, datetime):
        return v
    return None


def match(results, sheet_rows):
    """file name -> SheetRow (or None). Company updates (_n) pair with _CU rows by nearest date."""
    by_key = {}
    for sr in sheet_rows:
        by_key.setdefault(sr.key, []).append(sr)
    used = set()
    out = {}
    # a row that names its report file is that report's row, whatever its date says (dates get corrected by hand)
    by_file = {sr.values.get("Report File"): sr for sr in sheet_rows if sr.values.get("Report File")}
    for rf, *_ in results:
        if (sr := by_file.get(rf.name)) is not None:
            out[rf.name] = sr
            used.add(sr.row)
    # result updates first, then company updates in sequence order
    for rf, rec, row, _, _ in sorted(results, key=lambda r: (r[0].seq, r[0].name)):
        if rf.name in out:
            continue
        cands = [s for s in by_key.get((rf.ticker, rf.quarter_label, rf.broker), []) if s.row not in used]
        if not cands:
            out[rf.name] = None
            continue
        d = _d(row.get("Date")) if row else None
        if d and len(cands) > 1:
            cands.sort(key=lambda s: abs((_d(s.values.get("Date")) or datetime(1900, 1, 1)) - d))
        elif rf.seq:
            cands.sort(key=lambda s: _d(s.values.get("Date")) or datetime(1900, 1, 1))
        if rf.seq and d and _d(cands[0].values.get("Date")) and abs((_d(cands[0].values["Date"]) - d).days) > 10:
            out[rf.name] = None              # a CU row for another update
            continue
        out[rf.name] = cands[0]
        used.add(cands[0].row)
    return out
