"""AMBIT Insights / AMBIT Results Insights daily PDF -> report sections.

Page 1 is the index: category lines (INITIATION, UPDATES, THEMATIC, WEEKLY, RESULTS UPDATE...) then
"<Company> (BUY)" or "<Sector>" followed by the report title. Page 2 is "Whatsupp..." (never saved).
A report starts on the first page that carries its title; it ends before the next report, without the
trailing price-chart pages ("Source: ICE"), the disclaimer pages, and the derivatives/flipbook pages.
A page-1 link over an index entry means the daily holds only part of it: the full report is downloaded
from ambitresearch.co, which needs Sudhir's signed-in Chrome.
"""
import re
from datetime import datetime

import pdfkit
import rules
from universe import norm, resolve

CATEGORY = re.compile(r"^(DAILY|INITIATION|UPDATES?|THEMATIC|WEEKLY|MONTHLY|RESULTS? (UPDATE|PREVIEW|INSIGHTS?)|"
                      r"RESULTS?|COMPANY UPDATE|SECTOR UPDATE|ECONOMY|STRATEGY UPDATE|EVENT UPDATE|QUARTERLY)$")
HEAD_RATED = re.compile(r"^(.*?)\s*\(" + rules.RATING + r"\)\s*$", re.I)


def daily_date(path):
    m = re.search(r"_(\d{1,2}[A-Za-z]{3}\d{4})", path.name)
    return datetime.strptime(m.group(1), "%d%b%Y").strftime("%Y%m%d") if m else None


def toc(p1):
    """[(category, head, title)] from page 1."""
    m = re.search(r"AMBIT (RESULTS )?INSIGHTS\s*\n", p1)
    if not m:
        return []
    body = p1[m.end():]
    end = min([i for i in (body.find("Whatsupp"), body.find("Please refer to our website")) if i >= 0] or [len(body)])
    lines = [l.strip() for l in body[:end].split("\n") if l.strip()]
    if lines and re.match(r"^\d{1,2} \w+ \d{4}$", lines[0]):
        lines = lines[1:]
    out, cat, i = [], "", 0
    while i < len(lines):
        ln = lines[i]
        if CATEGORY.match(ln):
            cat = ln
            i += 1
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) and not CATEGORY.match(lines[i + 1]) else ""
        if nxt and HEAD_RATED.match(nxt):
            nxt = ""
        out.append([cat, ln, nxt])
        i += 2 if nxt else 1
    # a wrapped title shows up as an extra 'head' with no title: glue it back
    merged = []
    for e in out:
        if merged and not e[2] and merged[-1][2] and e[0] == merged[-1][0] and not HEAD_RATED.match(e[1]) \
                and not rules.match_any(rules.EXCLUDE["AMBIT"], e[1]) and not rules.macro_name(e[1]):
            merged[-1][2] += " " + e[1]
        else:
            merged.append(e)
    return merged


def page_kind(t):
    head = t[:400]
    if ("PRIVATE" in head.upper() and "CONFIDENTIAL" in head.upper()) or \
            (t.lstrip().startswith("Ambit Capital Pvt. Ltd.") and "AMBIT INSIGHTS" not in t[:250]
             and "AMBIT RESULTS INSIGHTS" not in t[:250]):
        return "derivatives"                           # inserted excerpt pages (derivatives, flipbook, chartbooks)
    if "Note: At certain times the Rating" in t or "Explanation of Investment Rating" in t or \
            ("Disclaimer" in t and len(t) > 6000) or "reliable and accurate. However, it has not been prepared" in t:
        return "disclaimer"
    if "Source: ICE, Ambit Capital research" in t and len(t) < 1100 and "Valuation Methodology" not in t:
        return "chart"
    return "body"


def _flat(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower().replace("’", "'"))


def parse(path):
    doc = pdfkit.open_pdf(path)
    texts = pdfkit.page_texts(doc)
    links = [(u, under) for u, under in pdfkit.page_links(doc, 0)
             if "ambitresearch.co/" in u and u.rstrip("/") not in ("http://ambitresearch.co", "https://ambitresearch.co")]
    doc.close()
    date = daily_date(path)
    kinds = [page_kind(t) for t in texts]
    flats = [_flat(t[:1800]) for t in texts]
    entries = toc(texts[0])
    sections, prev = [], 1                               # page index 1 = page 2 (Whatsupp)
    for cat, head, title in entries:
        key = _flat(title)[:28] if title else _flat(head)[:24]
        start = None
        for i in range(prev, len(texts)):
            if key and key in flats[i]:
                start = i
                break
        if start is None and title:                    # title reworded on the page: try the heading near the top
            hk = _flat(re.sub(r"(?i)chartbook|weekly", "", head))[:16]
            for i in range(prev, len(texts)):
                if hk and len(hk) > 4 and hk in _flat(texts[i][:350]):
                    start = i
                    break
        sections.append({"category": cat, "head": head, "title": title, "start": start, "link": None})
        if start is not None:
            prev = start + 1
    # each page-1 link belongs to the one index entry whose heading+title best matches the text under it
    for u, txt in links:
        ft, best, score = _flat(txt), None, 0
        for s in sections:
            sc = 0
            if s["title"] and _flat(s["title"])[:20] in ft:
                sc += 100 + len(_flat(s["title"])[:20])
            if _flat(s["head"]) and _flat(s["head"]) in ft:
                sc += 10 + len(_flat(s["head"]))
            if sc > score:
                best, score = s, sc
        if best is not None and best["link"] is None:
            best["link"] = u
    # page ranges
    starts = sorted(s["start"] for s in sections if s["start"] is not None)
    for s in sections:
        if s["start"] is None:
            s["pages"] = None
            continue
        later = [x for x in starts if x > s["start"]]
        end = (later[0] if later else len(texts)) - 1
        own = kinds[s["start"]]
        if own == "derivatives":                       # flipbook / derivatives: one page each in the daily
            end = s["start"]
        while end > s["start"] and kinds[end] != own and kinds[end] in ("chart", "disclaimer", "derivatives"):
            end -= 1
        # charts/disclaimers inside the range belong to the appendix: stop at the first one
        for i in range(s["start"] + 1, end + 1):
            if kinds[i] in ("disclaimer",) or (kinds[i] == "chart" and own != "chart"):
                end = i - 1
                break
        s["pages"] = [s["start"] + 1, end + 1]          # 1-based
    out = []
    for s in sections:
        out.append(classify(s, texts, date, path))
    return out, texts


def classify(s, texts, date, path):
    head, title, cat = s["head"], s["title"], s["category"]
    label = f"{head} :: {title}".strip(" :")
    item = {"broker": "AMBIT", "daily": path.name, "date": date, "heading": head, "title": title,
            "category": cat, "pages": s["pages"], "url": s["link"], "notes": []}
    if rules.match_any(rules.EXCLUDE["AMBIT"], label):
        item.update(kind="skip", notes=["excluded report type"])
        return item
    if rules.match_any(rules.ASK["AMBIT"], label):
        item["ask"] = True
    rated = HEAD_RATED.match(head)
    macro = rules.macro_name(head)
    if macro and rules.macro_name(title) in rules.TITLE_NAMES:   # e.g. "Strategy :: Coffee can portfolio_2026"
        macro = rules.macro_name(title)
    if rated or re.search(r"INITIATION|RESULTS", cat):
        name = rated.group(1).strip() if rated else head
        code = None
        if s["pages"]:
            body = "\n".join(texts[s["pages"][0] - 1: s["pages"][1]])
            codes = re.findall(r"\(([A-Z0-9&]+) IN,\s*" + rules.RATING + r"\)", body)
            # the company's own code: the one whose name appears right before it
            for c, _ in codes:
                code = c
                pre = body[max(0, body.find(f"({c} IN") - 60): body.find(f"({c} IN")]
                if norm(name).split()[:1] and norm(name).split()[0] in norm(pre):
                    break
        ticker, how = resolve("AMBIT", code, name)
        item.update(kind="company", name=name, code=code, ticker=ticker, how=how,
                    rating=rated.group(2).upper() if rated else None)
        item["result_update"] = bool(re.search(r"RESULTS? (UPDATE|INSIGHTS?)", cat) or "Results Insights" in path.name)
    elif macro:
        item.update(kind="macro", name=macro)
    else:
        item.update(kind="sector", name=rules.compact(head))
    if item["pages"] is None and not item["url"]:
        item["ask"] = True
        item["notes"].append("start page not found in the daily and no link: set pages by hand")
    if item["kind"] == "company" and item["pages"] and item["pages"][0] == item["pages"][1] and not item["url"]:
        item["ask"] = True
        item["notes"].append("only 1 page in the daily and no link: full report is probably on ambitresearch.co")
    if item["url"]:
        item["source"] = "browser"
        item["notes"].append("full report behind ambitresearch.co link (needs signed-in Chrome)")
    else:
        item["source"] = "split"
    return item
