"""NSE corporate actions (bonus, face-value split, consolidation) -> price multipliers.

The NSE site (nseindia.com/companies-listing/corporate-filings-actions) reads
/api/corporates-corporateActions?index=equities&from_date=dd-mm-yyyy&to_date=dd-mm-yyyy; it needs the cookies
the page sets, so the page is opened first. Results are kept in EVENTS_CSV (only bonus / split rows), so each run
fetches just the recent window and older history is fetched once.

multiplier = what a close before the ex-date is multiplied by:
  Bonus a:b (a new shares for every b held)        b / (a + b)       Bonus 1:1 -> 1/2, Bonus 1:2 -> 2/3
  Face value split from Rs X to Rs Y                Y / X             Rs 10 -> Rs 2 -> 1/5
  Consolidation from Rs X to Rs Y                   Y / X             Re 1 -> Rs 10 -> 10
"""
import csv
import math
import re
import time
from datetime import date, datetime, timedelta
from fractions import Fraction

import requests

from config import EVENTS_CSV, HISTORY_START

PAGE = "https://www.nseindia.com/companies-listing/corporate-filings-actions"
API = "https://www.nseindia.com/api/corporates-corporateActions"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/131.0 Safari/537.36",
           "Accept": "application/json, text/plain, */*", "Accept-Language": "en-US,en;q=0.9", "Referer": PAGE}
FIELDS = ["symbol", "series", "isin", "company", "ex_date", "record_date", "subject", "fetched"]

WANTED = re.compile(r"bonus|split|sub-?division|consolidation|demerger|arrangement|rights|reduction", re.I)
INDICES = ("equities", "sme")   # main board and SME platform
NOT_EQUITY = re.compile(r"ncrps|preference|debenture|warrant|ncd", re.I)
BONUS = re.compile(r"\bbonus\b\D{0,20}?(\d+)\s*:\s*(\d+)", re.I)
FACE = re.compile(r"(split|sub-?division|consolidation).*?from\s+(?:rs\.?|re\.?|inr)?\s*([\d.]+)\s*/?-?.*?"
                  r"to\s+(?:rs\.?|re\.?|inr)?\s*([\d.]+)", re.I)


def _num(x):
    return int(x) if x == int(x) else float(x)


def _split_note(old, new):
    return f"Stock Split Ratio {_num(new)}:{_num(old)}" if new < old else f"Consolidation {_num(old)}:{_num(new)}"


def candidates(subject):
    """Every reading of the subject as (multiplier, note), the literal one first. Each ratio is also read the
    other way round (Bonus 1:2 as 2:1, a split's from/to swapped), because NSE text is sometimes entered that way;
    the price gap on the ex-date decides (choose)."""
    if NOT_EQUITY.search(subject):
        return []
    parts = []
    for part in re.split(r"\s+/\s+|;|\band\b(?=\s*(?:bonus|face|split|consol))", subject, flags=re.I):
        b = BONUS.search(part)
        if b:
            a, held = int(b.group(1)), int(b.group(2))
            if a and held:
                parts.append([(Fraction(held, a + held), f"Bonus {a}:{held}"),
                              (Fraction(a, a + held), f"Bonus {held}:{a}")])
            continue
        f = FACE.search(part)
        if f:
            old, new = Fraction(f.group(2)), Fraction(f.group(3))
            if old and new and old != new:
                parts.append([(new / old, _split_note(old, new)), (old / new, _split_note(new, old))])
    out = [(Fraction(1), [])]
    for readings in parts:
        out = [(m * pm, notes + [pn]) for m, notes in out for pm, pn in readings]
    seen, res = set(), []
    for m, notes in out:
        if m != 1 and m not in seen:
            seen.add(m)
            res.append((m, " & ".join(notes)))
    return res


def choose(cands, move):
    """The reading whose multiplier best explains the raw ex-date price ratio `move` (close / previous close)."""
    return min(cands, key=lambda c: abs(math.log(move / float(c[0])))) if cands and move > 0 else None


def parse(subject):
    """(multiplier as Fraction, note for stock_split_probability) or (None, reason): the literal reading."""
    if NOT_EQUITY.search(subject):
        return None, "not equity shares"
    c = candidates(subject)
    return c[0] if c else (None, "no ratio found")


def _session():
    s = requests.Session()
    s.headers.update(HEADERS)
    s.get(PAGE, timeout=30)
    return s


def fetch(start, end):
    """Bonus / split (and demerger / rights, for the report) rows with an ex-date in [start, end] (dates)."""
    out = []
    for index in INDICES:
        out += _fetch(index, start, end)
    return out


def _fetch(index, start, end):
    s, out = _session(), []
    cur = start
    while cur <= end:
        stop = min(end, cur + timedelta(days=364))
        for attempt in range(4):
            try:
                r = s.get(API, params={"index": index, "from_date": cur.strftime("%d-%m-%Y"),
                                       "to_date": stop.strftime("%d-%m-%Y")}, timeout=60)
                r.raise_for_status()
                rows = r.json()
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(3 * (attempt + 1))
                s = _session()
        now = datetime.now().isoformat(timespec="seconds")
        for x in rows:
            subj = (x.get("subject") or "").strip()
            if not WANTED.search(subj):
                continue
            out.append({"symbol": (x.get("symbol") or "").strip().upper(), "series": x.get("series") or "",
                        "isin": x.get("isin") or "", "company": x.get("comp") or "",
                        "ex_date": _d(x.get("exDate")), "record_date": _d(x.get("recDate")),
                        "subject": subj, "fetched": now})
        cur = stop + timedelta(days=1)
    return [r for r in out if r["ex_date"]]


def _d(text):
    try:
        return datetime.strptime(text, "%d-%b-%Y").date().isoformat()
    except (TypeError, ValueError):
        return ""


def load_cache():
    if not EVENTS_CSV.exists():
        return []
    with open(EVENTS_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_cache(rows):
    EVENTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["ex_date"], r["symbol"], r["subject"]))
    tmp = EVENTS_CSV.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(EVENTS_CSV)


def refresh(lookback_days, full=False, log=print):
    """Update the cache: the whole history the first time (or with full=True), else the last lookback_days
    plus 60 days ahead (announced ex-dates). Returns all cached rows."""
    cached = load_cache()
    today = date.today()
    start = date.fromisoformat(HISTORY_START) if (full or not cached) else today - timedelta(days=lookback_days)
    new = fetch(start, today + timedelta(days=60))
    key = lambda r: (r["symbol"], r["ex_date"], r["subject"])
    merged = {key(r): r for r in cached}
    added = sum(1 for r in new if key(r) not in merged)
    for r in new:
        merged.setdefault(key(r), r)
    save_cache(list(merged.values()))
    log(f"NSE corporate actions {start} .. {today + timedelta(days=60)}: {len(new)} rows (bonus, split, demerger, rights), "
        f"{added} new; cache {EVENTS_CSV.name} has {len(merged)}")
    return list(merged.values())


def other_actions(rows):
    """symbol -> [(ex_date, subject)] for actions that do not change the share count (demerger, rights, ...)."""
    out = {}
    for r in rows:
        if parse(r["subject"])[0] is None:
            out.setdefault(r["symbol"], []).append((r["ex_date"], r["subject"]))
    return out


def events(rows):
    """Cached rows -> list of dict(symbol, ex_date, mult, note, subject); one per symbol and ex-date."""
    by = {}
    for r in rows:
        mult, note = parse(r["subject"])
        k = (r["symbol"], r["ex_date"])
        e = by.setdefault(k, {"symbol": r["symbol"], "ex_date": r["ex_date"], "mult": Fraction(1), "notes": [],
                              "subjects": [], "skipped": []})
        if mult is None:
            e["skipped"].append(f"{r['subject']} ({note})")
            continue
        if r["subject"] in e["subjects"]:
            continue
        e["mult"] *= mult
        e["notes"].append(note)
        e["subjects"].append(r["subject"])
        cs = candidates(r["subject"])
        e["cands"] = [(m1 * m2, " & ".join(x for x in (n1, n2) if x)) for m1, n1 in e.get("cands", [(Fraction(1), "")])
                      for m2, n2 in cs]
    out = []
    for e in by.values():
        if e["mult"] != 1:
            e["note"] = " & ".join(e["notes"])[:50]
            lit = [c for c in e["cands"] if c[0] == e["mult"]][:1]
            e["cands"] = lit + [c for c in e["cands"] if c[0] != e["mult"] and c[0] != 1]
            out.append(e)
    return sorted(out, key=lambda e: (e["ex_date"], e["symbol"]))
