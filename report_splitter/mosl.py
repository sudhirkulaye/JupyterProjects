"""MOSL Morning India daily PDF -> report sections.

Most reports have 2-3 summary pages whose first page carries a link to the full PDF on
ftp.motilaloswal.com (public, downloads without login). The link's file name tells what it is:
  MSIL-20261209-MOFSL-CU-PG020.pdf        company (RU result, CU update, IC initiation, CO corner office, AR annual report)
  LIFE-INSURANCE-20261208-MOFSL-SU-PG008  sector update
  ECO-EAI_20261208-MOFSL-ES-PG010         EcoScope (economy)
  PG020 = page count of the full report (used to verify the download).
A page may carry several links (an old initiation next to today's update): the latest date wins (as MOSLPDFExtractor).
Reports without a link (monthly auto volumes, a 1-page EcoScope, Angel One business update) are split
from the daily; they are found from the page-1 "Other Updates" list.
"""
import re
from urllib.parse import unquote

import pdfkit
import rules
from universe import resolve

LINK = re.compile(r"/(?:emailer/)?Research/\d{4}/([^/?#]+?)\.pdf", re.I)
DATE8 = re.compile(r"(?<!\d)(20\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))(?!\d)")


def report_links(doc, i):
    out = []
    for u, _ in pdfkit.page_links(doc, i):
        if "Inst_ftpFileDownload" in u and "Path=" in u:
            u = unquote(u.split("Path=", 1)[1])
        u = re.sub(r"(\.pdf).*$", r"\1", u, flags=re.I)          # drop tracking query (&Email=...)
        m = LINK.search(u)
        if m and "VALUATION SUMMARY" not in unquote(u).upper():
            out.append((u, unquote(m.group(1))))
    return out


def latest(links):
    def d(x):
        ds = DATE8.findall(x[1])
        return max(ds) if ds else ""
    return sorted(links, key=d, reverse=True)[0] if links else None


def parse_name(fname):
    """'MSIL-20261209-MOFSL-CU-PG020' -> dict(code='MSIL', type='CU', pages=20, words='MSIL')."""
    pg = re.search(r"PG(\d+)", fname)
    m = DATE8.search(fname)
    before = fname[:m.start()].strip("-_ ") if m else fname
    after = fname[m.end():] if m else ""
    typ = None
    for t in re.findall(r"[-_]([A-Z]{2,3})(?=[-_]PG|$)", after):
        typ = t
    return {"code": before, "type": typ, "pages": int(pg.group(1)) if pg else None, "words": before}


def tail_kind(t, links):
    if re.search(r"N\s*O\s*T\s*E\s*S", t[:200]) or "Explanation of Investment Rating" in t or \
            "not a registered broker - dealer" in t:
        return "tail"
    if any("Valuation%20Summary" in u or "Valuation Summary" in u for u, _ in links):
        return "tail"                                  # MOST valuation table + price-performance pages
    if any("youtube.com" in u for u, _ in links):
        return "media"
    return "body"


def toc_updates(p1):
    """Names listed on page 1 under 'Cos/Sector Key Highlights' and 'Other Updates'."""
    m = re.search(r"Cos/Sector\s+Key Highlights(.*?)Research covered", p1, re.S)
    if not m:
        return []
    block = m.group(1)
    names = []
    for line in block.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("Other Updates"):
            line = line[len("Other Updates"):]
        names += [x.strip() for x in line.split("|") if x.strip()]
    return names


def parse(path):
    doc = pdfkit.open_pdf(path)
    texts = pdfkit.page_texts(doc)
    m = DATE8.search(path.name)
    date = m.group(1) if m else None
    raw_links = [pdfkit.page_links(doc, i) for i in range(len(texts))]
    rep = [report_links(doc, i) for i in range(len(texts))]
    doc.close()
    kinds = [tail_kind(t, l) for t, l in zip(texts, raw_links)]
    starts = {i: latest(rep[i]) for i in range(2, len(texts)) if rep[i]}
    # a link to an old report (>10 days before the daily) is a reference inside another report, not a new one
    from datetime import datetime as _dt
    for i in list(starts):
        ds = DATE8.findall(starts[i][1])
        if ds and date and (_dt.strptime(date, "%Y%m%d") - _dt.strptime(max(ds), "%Y%m%d")).days > 10 and i - 1 in starts:
            del starts[i]
    first_tail = next((i for i in range(2, len(texts)) if kinds[i] == "tail"), len(texts))
    listed = toc_updates(texts[0])

    def ranges(start_pages):
        out = {}
        for i in start_pages:
            later = [x for x in start_pages if x > i] + [first_tail]
            end = min(later) - 1
            while end > i and kinds[end] != "body":
                end -= 1
            out[i] = end
        return out

    # 1) linked reports
    rng = ranges(sorted(starts))
    items = [classify_linked(path, date, texts, i, rng[i], *starts[i]) for i in sorted(starts)]
    # 2) names on page 1 not covered by a linked report: find their first page by name
    uncovered = [n for n in listed if not any(_covers(n, it, texts) for it in items)]
    nolink = {}
    for name in uncovered:
        key_l = _key(name).lower()
        for i in range(2, first_tail):
            if i in starts or i in nolink:
                continue
            if key_l and key_l in texts[i][:900].lower():
                nolink[i] = name
                break
    if nolink:
        rng = ranges(sorted(set(starts) | set(nolink)))
        for it in items:
            it["pages"][1] = rng[it["pages"][0] - 1] + 1
        items += [classify_nolink(path, date, texts, i, rng[i], nolink[i]) for i in sorted(nolink)]
        items.sort(key=lambda it: it["pages"][0])
    missing = [n for n in uncovered if n not in nolink.values() and not rules.match_any(rules.EXCLUDE["MOSL"], n)]
    for it in items:
        if missing and it.get("source") == "download" and it["pages"][1] - it["pages"][0] >= 3:
            it["notes"].append(f"{it['pages'][1] - it['pages'][0] + 1} daily pages: the last ones may be an unlinked report ({', '.join(missing)})")
    for name in missing:
        items.append({"broker": "MOSL", "daily": path.name, "date": date, "heading": name, "title": "",
                      "kind": "check", "pages": None, "url": None, "source": "none",
                      "notes": ["listed on page 1, no link and no page found by name: find its pages (run.py pages) or confirm it is inside another report"]})
    return items, texts


def _top(t, n=6):
    lines = [l.strip() for l in t.split("\n") if l.strip()]
    return " | ".join(lines[1:n])[:160]


def classify_linked(path, date, texts, i, end, url, fname):
    info = parse_name(fname)
    text = texts[i]
    item = {"broker": "MOSL", "daily": path.name, "date": date, "heading": info["words"], "title": _top(text),
            "pages": [i + 1, end + 1], "url": url, "expected_pages": info["pages"], "link_type": info["type"],
            "source": "download", "notes": []}
    label = f"{fname} {_top(text)}"
    item["listed_as"] = _listed_guess(texts[0], text)
    if rules.match_any(rules.EXCLUDE["MOSL"], fname):
        item.update(kind="skip", notes=["excluded report type"])
        return item
    if rules.match_any(rules.ASK["MOSL"], fname):
        item["ask"] = True
    bbg = re.search(r"Bloomberg\s+([A-Z0-9&]+)\s+IN\b", text)
    words = re.split(r"[-_ ]|%20", info["words"])
    if info["type"] in rules.MOSL_COMPANY_TYPES and len(words) == 1:
        code = bbg.group(1) if bbg else info["code"]
        name = re.search(r"\b([A-Z][A-Za-z&.' ]{2,40}?)\s*\(" + re.escape(info["code"]) + r"\)", text)
        ticker, how = resolve("MOSL", code, name.group(1) if name else None)
        if not ticker and code != info["code"]:
            ticker, how = resolve("MOSL", info["code"], None)
        q = re.search(r"\b([1-4])QFY(\d{2})\s+Results?\s+Update", text[:1500]) if info["type"] == "RU" else None
        item.update(kind="company", code=code, ticker=ticker, how=how, name=name.group(1) if name else None,
                    result_update=info["type"] == "RU", result_quarter=f"FY{q.group(2)}Q{q.group(1)}" if q else None)
        return item
    macro = rules.macro_name(info["words"]) or (rules.macro_name(_top(text)) if "ECOSCOPE" in text[:300] else None)
    if macro == "EcoScope" and "ECOSCOPE" not in text[:400].upper():
        macro = "Economy" if re.search(r"\bEconomy\b", text[:300]) else macro
    if macro:
        item.update(kind="macro", name=macro)
        return item
    from universe import sector_folder
    full = rules.compact(info["words"])
    first = rules.compact(words[0]) if words else full
    name = full if sector_folder(full) or not sector_folder(first) else first
    item.update(kind="sector", name=name)
    item["notes"].append(f"sector name from link '{info['words']}': check against the page title")
    return item


def _listed_guess(p1, text):
    return ""


def _covers(name, item, texts):
    from universe import norm
    if item.get("listed_as") and item["listed_as"] == name:
        return True
    key = _key(name)
    if item.get("ticker"):
        full = re.sub(r"\(.*?\)", "", name).split()
        for n in (3, 2, 1):
            if len(full) >= n and resolve("MOSL", None, " ".join(full[:n]))[0] == item["ticker"]:
                return True
    if not item.get("pages"):
        return False
    page = norm(texts[item["pages"][0] - 1][:900] + " " + item.get("heading", ""))
    words = [w for w in norm(key).split() if len(w) > 1 and w not in ("update", "updates", "financials", "sectors")][:2]
    return bool(words) and all(w[:5] in page for w in words)


def _key(name):
    """'Sectors (Life Insurance)' -> 'Life Insurance'; 'Fortis Healthcare One IHH platform...' -> 'Fortis Healthcare'."""
    m = re.search(r"\((.*?)\)", name)
    if m and re.match(r"(?i)sectors?|economy|ecoscope", name):
        return m.group(1)
    name = re.sub(r"\(.*?\)", "", name).strip()
    words = name.split()
    return " ".join(words[:2]) if len(words) > 3 else name


def classify_nolink(path, date, texts, i, end, listed):
    text = texts[i]
    item = {"broker": "MOSL", "daily": path.name, "date": date, "heading": listed, "title": _top(text),
            "pages": [i + 1, end + 1], "url": None, "source": "split", "listed_as": listed,
            "notes": ["no download link: pages split from the daily (check the page range)"]}
    if rules.match_any(rules.EXCLUDE["MOSL"], listed):
        item.update(kind="skip", notes=["excluded report type"])
        return item
    macro = rules.macro_name(listed) or ("EcoScope" if "ECOSCOPE" in text[:400].upper() else None)
    if macro:
        item.update(kind="macro", name=macro)
        return item
    ticker, how = resolve("MOSL", None, listed)
    if ticker:
        item.update(kind="company", ticker=ticker, how=how, name=listed, result_update=False)
        return item
    item.update(kind="sector", name=rules.compact(listed))
    return item
