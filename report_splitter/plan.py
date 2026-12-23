"""Plan -> apply -> verify for one daily PDF.

A plan is work/plans/<daily name>.json: one item per report with where it goes and how it is made
(split pages from the daily, download the MOSL link, or a browser download for AMBIT links).
Claude reviews the plan (items marked ask/check), edits it with `run.py set`, then applies it.
Nothing is ever overwritten: the file name is chosen at apply time with the next free _n suffix.
"""
import csv
import json
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

import pdfkit
import rules
import naming
import universe as U
from config import LOG_CSV, PLANS

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131 Safari/537.36"}


# ---------------------------------------------------------------- build
def build(daily: Path):
    daily = Path(daily)
    if "MORNING_INDIA" in daily.name.upper():
        import mosl
        items, texts = mosl.parse(daily)
    else:
        import ambit
        items, texts = ambit.parse(daily)
    latest_q = U.quarters()[0]
    for n, it in enumerate(items, 1):
        it["id"] = n
        finalize(it, texts, latest_q)
    plan = {"daily": str(daily), "created": datetime.now().isoformat(timespec="seconds"), "items": items}
    save(plan)
    return plan


def finalize(it, texts, latest_q):
    it.setdefault("notes", [])
    it.setdefault("ask", False)
    if it["kind"] in ("skip", "check"):
        it["status"] = it["kind"]
        return
    broker = it["broker"]
    if it["kind"] == "company":
        t = it.get("ticker")
        if not t:
            it["ask"] = True
            it["notes"].append(f"ticker not resolved ({it.get('how')}): set ticker=")
            it["status"] = "ask"
            return
        last = U.industry_folder(t)
        folder, grp = U.classified_folder(t)
        if folder and last and folder != last:
            it["notes"].append(f"classified '{grp}' -> {folder} (earlier reports filed in {last}; "
                               f"older files not moved; confirm, or set folder=)")
            it["ask"] = True
        elif grp and not folder:
            it["notes"].append(f"group '{grp}' has no report folder yet: using last-filed folder {last}")
        folder = folder or last
        if not folder:
            sug, ind = U.suggest_industry(t)
            folder = sug
            it["ask"] = True
            it["notes"].append(f"new ticker (not filed in last quarters); BSE industry '{ind}'; suggested folder {sug}")
        rq = it.get("result_quarter") or (_result_quarter(texts, it) if it.get("result_update") else None)
        q, why = U.report_quarter(t, rq)
        if U.quarter_key(q) > U.quarter_key(latest_q):
            it["notes"].append(f"result for {q}, newer than latest folder {latest_q}: folder {q} will be created")
        elif q != latest_q:
            it["notes"].append(f"quarter {q}: {why}")
        it["quarter"], it["folder"] = q, folder
        it["base"] = f"{q}_{t}_{broker}"
    else:
        name = it.get("name")
        own = _item_texts(it, texts)
        if it["kind"] == "sector":
            folder, token = naming.sector_target(name, " ".join(own)[:1500])
            if not folder:
                it["ask"] = True
                it["notes"].append(f"no Sector group known for '{name}': set folder=<Group> name=<SubSector> (see naming.TOK)")
            elif token != name:
                it["notes"].append(f"sector name '{name}' -> {folder}\\{token}")
                name = it["name"] = token
            it["folder"] = folder
        if it["kind"] == "macro" and name in rules.MACRO_DIR_OVERRIDE:
            it["folder"] = rules.MACRO_DIR_OVERRIDE[name]
        elif it["kind"] == "macro" and name not in rules.TITLE_NAMES:
            series = naming.macro_target(name, broker, own, it.get("expected_pages") or 0)
            if series and series != name:
                it["notes"].append(f"macro name '{name}' -> series {series}")
                name = it["name"] = series
        it["base"] = f"{it['date']}_{name}_{broker}"
    if it.get("folder") or it["kind"] == "macro":
        d = U.dest_dir(it["kind"], it.get("folder"), it.get("quarter"))
        it["dest_dir"] = str(d)
        it["proposed"] = U.next_name(d, it["base"]).name
        dup = already_saved(it, texts, d)
        if dup:
            it["notes"].append(f"looks already saved as {dup}")
            it["status"] = "exists"
            return
    if it["source"] == "browser":
        it["status"] = "ask" if it["ask"] else "browser"
    else:
        it["status"] = "ask" if it["ask"] else "planned"


def _item_texts(it, texts):
    """Opening text of the item: its daily pages (up to 3), else its TOC heading and title."""
    pg = it.get("pages")
    if pg and texts:
        return [texts[i - 1] for i in range(pg[0], min(pg[1], pg[0] + 2) + 1) if 0 < i <= len(texts)]
    return [f"{it.get('heading') or ''} {it.get('title') or ''}"]


def _result_quarter(texts, it):
    if not it.get("pages"):
        return None
    m = re.search(r"\b([1-4])QFY(\d{2})\b", texts[it["pages"][0] - 1][:800])
    if not m:
        return None
    q, y = m.groups()
    return f"FY{y}Q{q}"


def _flat(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def already_saved(it, texts, d):
    """Existing version of this base whose first page is this report's first page (split) or that was saved
    on/after the daily's date from the same link (download)."""
    olds = U.existing_versions(d, it["base"])
    if not olds:
        return None
    if it.get("pages"):
        mine = _flat(texts[it["pages"][0] - 1])[:600]
        n = it["pages"][1] - it["pages"][0] + 1
    for f in olds:
        ft = _flat(pdfkit.first_text(f, pages=2))
        if it.get("pages") and it["source"] == "split" and ft[:600] == mine and pdfkit.page_count(f) == n:
            return f.name
        if it.get("expected_pages") and pdfkit.page_count(f) == it["expected_pages"] and \
                time.strftime("%Y%m%d", time.localtime(f.stat().st_mtime)) >= it["date"]:
            code = (it.get("code") or "").lower()
            saved = datetime.fromtimestamp(f.stat().st_mtime)
            if not code or code in ft or (saved - datetime.strptime(it["date"], "%Y%m%d")).days <= 5:
                return f.name
        if it["source"] == "browser" and time.strftime("%Y%m%d", time.localtime(f.stat().st_mtime)) >= it["date"] \
                and it.get("pages") and pdfkit.page_count(f) > (it["pages"][1] - it["pages"][0] + 1):
            return f.name
    return None


# ---------------------------------------------------------------- storage
def plan_path(daily):
    return PLANS / (Path(daily).stem + ".json")


def save(plan):
    PLANS.mkdir(parents=True, exist_ok=True)
    plan_path(plan["daily"]).write_text(json.dumps(plan, indent=1, ensure_ascii=False), encoding="utf-8")


def load(ref):
    p = Path(ref)
    if not p.suffix == ".json":
        p = plan_path(ref)
    if not p.exists():
        cands = sorted(PLANS.glob(f"*{ref}*.json"))
        if len(cands) != 1:
            raise SystemExit(f"plan not found or ambiguous: {ref} -> {[c.name for c in cands]}")
        p = cands[0]
    return json.loads(p.read_text(encoding="utf-8"))


def log(row):
    new = not LOG_CSV.exists()
    with open(LOG_CSV, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "daily", "id", "status", "source", "dest", "pages", "note"])
        w.writerow([datetime.now().isoformat(timespec="seconds")] + row)


# ---------------------------------------------------------------- apply
def _target(it):
    if it["kind"] == "company" and not it.get("folder"):
        raise ValueError("no industry folder")
    if it["kind"] == "sector" and not it.get("folder"):
        raise ValueError("no sector folder")
    d = U.dest_dir(it["kind"], it.get("folder"), it.get("quarter"))
    it["base"] = (f"{it['quarter']}_{it['ticker']}_{it['broker']}" if it["kind"] == "company"
                  else f"{it['date']}_{it['name']}_{it['broker']}")
    return d, U.next_name(d, it["base"])


def download(url):
    import requests
    r = requests.get(url, headers=UA, timeout=90)
    if r.status_code != 200 or not pdfkit.is_pdf(r.content):
        raise RuntimeError(f"HTTP {r.status_code}, {r.headers.get('content-type')}: not a PDF")
    return r.content


def apply(plan, ids=None, force_ask=False):
    done = []
    for it in plan["items"]:
        if ids and it["id"] not in ids:
            continue
        st = it.get("status")
        if st not in ("planned",) and not (force_ask and st == "ask"):
            continue
        try:
            d, dest = _target(it)
            d.mkdir(parents=True, exist_ok=True)
            if it["source"] == "download":
                try:
                    data = download(it["url"])
                    for f in U.existing_versions(d, it["base"]):
                        if f.stat().st_size == len(data) and pdfkit.sha1(f) == __import__("hashlib").sha1(data).hexdigest() \
                                or _same_content(f, data):
                            it.update(status="exists", out=str(f))
                            it["notes"].append(f"identical file already there: {f.name}")
                            raise StopIteration
                    tmp = dest.with_suffix(".part")
                    tmp.write_bytes(data)
                    tmp.rename(dest)
                except StopIteration:
                    log([Path(plan["daily"]).name, it["id"], "exists", "download", it["out"], "", "identical"])
                    continue
                except Exception as e:
                    if not it.get("pages"):
                        raise
                    it["notes"].append(f"download failed ({e}); split pages {it['pages']} from the daily instead")
                    it["source"] = "split"
                    pdfkit.split(plan["daily"], it["pages"][0], it["pages"][1], dest)
            elif it["source"] == "split":
                tmp = dest.with_name(dest.stem + ".part.pdf")
                pdfkit.split(plan["daily"], it["pages"][0], it["pages"][1], tmp)
                sig = pdfkit.text_sig(tmp)
                same = next((f for f in U.existing_versions(d, it["base"]) if pdfkit.text_sig(f) == sig), None)
                if same:
                    tmp.unlink()
                    it.update(status="exists", out=str(same))
                    it["notes"].append(f"same pages already filed as {same.name}")
                    log([Path(plan["daily"]).name, it["id"], "exists", "split", str(same), "", "identical"])
                    continue
                tmp.rename(dest)
            else:
                continue
            it.update(status="done", out=str(dest))
            done.append(it)
            log([Path(plan["daily"]).name, it["id"], "done", it["source"], str(dest), pdfkit.page_count(dest), ""])
        except Exception as e:
            it["status"] = "failed"
            it["notes"].append(f"apply failed: {e}")
            log([Path(plan["daily"]).name, it["id"], "failed", it["source"], "", "", str(e)])
    save(plan)
    return done


def ingest(plan, item_id, file):
    """File a PDF that Chrome downloaded for a browser item (copy; the download stays where it is)."""
    it = next(i for i in plan["items"] if i["id"] == item_id)
    file = Path(file)
    if not pdfkit.is_pdf(file.read_bytes()[:2048]):
        raise SystemExit(f"{file} is not a PDF")
    d, dest = _target(it)
    sig = pdfkit.text_sig(file)          # AMBIT stamps each download, so compare content, not bytes
    for f in U.existing_versions(d, it["base"]):
        if pdfkit.sha1(f) == pdfkit.sha1(file) or pdfkit.text_sig(f) == sig:
            it.update(status="exists", out=str(f))
            save(plan)
            return f
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(file, dest)
    it.update(status="done", out=str(dest), source="browser")
    it["notes"].append(f"from {file.name}")
    log([Path(plan["daily"]).name, it_id_str(it), "done", "browser", str(dest), pdfkit.page_count(dest), file.name])
    save(plan)
    return dest


def it_id_str(it):
    return it["id"]


def recent_downloads(since_ts, folder=None):
    from config import DOWNLOADS
    folder = Path(folder or DOWNLOADS)
    return sorted((f for f in folder.glob("*.pdf") if f.stat().st_mtime >= since_ts), key=lambda f: f.stat().st_mtime)


# ---------------------------------------------------------------- verify
def verify(plan):
    rows = []
    for it in plan["items"]:
        if it.get("status") not in ("done", "exists"):
            rows.append((it["id"], it.get("status"), "", "not filed"))
            continue
        f = Path(it["out"]) if it.get("out") else None
        if not f or not f.exists():
            rows.append((it["id"], "MISSING", str(f), "output file not found"))
            continue
        n = pdfkit.page_count(f)
        issues = []
        if n <= 0:
            issues.append("not readable as PDF")
        if it["source"] == "split" and it.get("pages") and n != it["pages"][1] - it["pages"][0] + 1:
            issues.append(f"pages {n} != {it['pages'][1] - it['pages'][0] + 1}")
        if it["source"] == "download" and it.get("expected_pages") and n != it["expected_pages"]:
            issues.append(f"pages {n} != PG{it['expected_pages']:03d} in link")
        t = _flat(pdfkit.first_text(f, pages=2))
        keys = [k for k in (it.get("code"), it.get("ticker"), it.get("name"), it.get("heading")) if k]
        if it["kind"] == "company" and keys and not any(_flat(k)[:8] in t for k in keys):
            issues.append("company name/code not on first pages")
        if it["source"] == "browser" and it.get("pages") and n <= it["pages"][1] - it["pages"][0] + 1:
            issues.append("browser download not longer than the daily excerpt")
        rows.append((it["id"], "OK" if not issues else "CHECK", str(f), "; ".join(issues) or f"{n} pages"))
    return rows


def _same_content(f, data):
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as t:
        t.write(data)
    try:
        return pdfkit.text_sig(f) == pdfkit.text_sig(t.name)
    finally:
        os.unlink(t.name)
