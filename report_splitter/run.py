"""Daily report splitter for AMBIT Insights and MOSL Morning India.

  python run.py plan ambit|mosl|both [--date 20261210] [--file PATH]   build plan(s), print them
  python run.py show PLAN                       print a plan (PLAN = daily name, date or part of it)
  python run.py pages DAILY [FROM-TO]           first lines + links of each page (to check a range)
  python run.py set PLAN ID key=value ...       edit an item: ticker= folder= name= pages=3-10 kind= source= quarter= status=
  python run.py apply PLAN [--ids 1,3]          file every 'planned' item (split / download); never overwrites
  python run.py browser PLAN                    list AMBIT links to open in Sudhir's Chrome
  python run.py ingest PLAN ID FILE             file a PDF that Chrome downloaded for item ID
  python run.py downloads [--minutes 60]        PDFs that landed in Downloads recently
  python run.py verify PLAN                     check every filed output (exists, page count, right company)
  python run.py learn-aliases                   rebuild broker code -> ticker map from filed PDFs
  python run.py refresh-universe                reload stock_universe from MySQL
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import plan as P
import universe as U
from config import AMBIT_DAILY, MOSL_DAILY


# Opening an AMBIT link in Chrome's PDF viewer and clicking its download icon pops a Save As dialog.
# Instead fetch the link with the page's own session and save it through a download link: lands in Downloads directly.
FETCH_JS = ("const r = await fetch('URL', {credentials:'include'}); const b = await r.blob(); "
            "const head = new TextDecoder().decode(await b.slice(0,5).arrayBuffer()); let name = null; "
            "if (head === '%PDF-') { name = 'RS_' + decodeURIComponent(r.url.split('/').pop()); "
            "const a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = name; "
            "document.body.appendChild(a); a.click(); a.remove(); } ({status: r.status, finalUrl: r.url, size: b.size, head, name})")


def dailies(which, date=None):
    out = []
    if which in ("ambit", "both"):
        fs = sorted(AMBIT_DAILY.glob("Ambit*Insights_*.pdf"), key=lambda f: f.stat().st_mtime)
        if date:
            tag = datetime.strptime(date, "%Y%m%d").strftime("%d%b%Y")
            fs = [f for f in fs if f.stem.endswith(tag) or f.stem.endswith(tag.lstrip("0"))]
        else:
            last = fs[-1].stem.split("_")[-1] if fs else None
            fs = [f for f in fs if f.stem.endswith("_" + last)] if last else []
        out += fs
    if which in ("mosl", "both"):
        fs = sorted(MOSL_DAILY.glob("MORNING_INDIA-*.pdf"))
        fs = [f for f in fs if date in f.name] if date else fs[-1:]
        out += fs
    return out


def show(plan):
    print(f"\n=== {Path(plan['daily']).name}  ({len(plan['items'])} items)")
    for it in plan["items"]:
        pages = f"p{it['pages'][0]}-{it['pages'][1]}" if it.get("pages") else "p?"
        where = it.get("proposed") or ""
        if it.get("out"):
            where = Path(it["out"]).name
        dest = it.get("folder") or ("MacroEconomy" if it.get("kind") == "macro" else "")
        tick = it.get("ticker") or it.get("name") or ""
        print(f"[{it['id']:>2}] {it.get('status', ''):8} {it.get('kind', ''):7} {pages:9} {it.get('source', ''):8} "
              f"{tick:14} -> {dest} \\ {where}")
        print(f"      {it.get('heading', '')} :: {(it.get('title') or '')[:90]}")
        if it.get("url"):
            print(f"      link: {it['url']}")
        for n in it.get("notes", []):
            print(f"      ! {n}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan"); a.add_argument("which", choices=["ambit", "mosl", "both"])
    a.add_argument("--date"); a.add_argument("--file")
    a = sub.add_parser("show"); a.add_argument("plan")
    a = sub.add_parser("pages"); a.add_argument("daily"); a.add_argument("range", nargs="?")
    a = sub.add_parser("set"); a.add_argument("plan"); a.add_argument("id", type=int); a.add_argument("kv", nargs="+")
    a = sub.add_parser("apply"); a.add_argument("plan"); a.add_argument("--ids"); a.add_argument("--include-ask", action="store_true")
    a = sub.add_parser("browser"); a.add_argument("plan")
    a = sub.add_parser("ingest"); a.add_argument("plan"); a.add_argument("id", type=int); a.add_argument("file")
    a = sub.add_parser("downloads"); a.add_argument("--minutes", type=int, default=60)
    a = sub.add_parser("verify"); a.add_argument("plan")
    sub.add_parser("learn-aliases"); sub.add_parser("refresh-universe")
    args = ap.parse_args()

    if args.cmd == "plan":
        files = [Path(args.file)] if args.file else dailies(args.which, args.date)
        if not files:
            print("no daily PDF found"); return
        for f in files:
            show(P.build(f))
    elif args.cmd == "show":
        show(P.load(args.plan))
    elif args.cmd == "pages":
        import pdfkit
        f = Path(args.daily)
        if not f.exists():
            f = next((d for d in list(AMBIT_DAILY.glob("*.pdf")) + list(MOSL_DAILY.glob("*.pdf")) if args.daily in d.name), f)
        doc = pdfkit.open_pdf(f)
        texts = pdfkit.page_texts(doc)
        lo, hi = (map(int, args.range.split("-")) if args.range else (1, len(texts)))
        for i in range(lo - 1, min(hi, len(texts))):
            lines = [l.strip() for l in texts[i].split("\n") if l.strip()]
            links = [u for u, _ in pdfkit.page_links(doc, i) if "mailto" not in u]
            print(f"--- p{i + 1} ({len(texts[i])} ch) " + " | ".join(lines[:7])[:260])
            for u in links[:4]:
                print(f"      link: {u}")
    elif args.cmd == "set":
        pl = P.load(args.plan)
        it = next(i for i in pl["items"] if i["id"] == args.id)
        for kv in args.kv:
            k, v = kv.split("=", 1)
            if k == "pages":
                s, e = v.split("-"); v = [int(s), int(e)]
            elif k == "ticker":
                v = v.upper()
                it["folder"] = it.get("folder") if it.get("ticker") == v else (U.industry_folder(v) or it.get("folder"))
            it[k] = v
        if it.get("kind") in ("company", "sector", "macro"):
            it["base"] = (f"{it.get('quarter') or U.quarters()[0]}_{it.get('ticker')}_{it['broker']}"
                          if it["kind"] == "company" else f"{it['date']}_{it.get('name')}_{it['broker']}")
            if it["kind"] == "company":
                it.setdefault("quarter", U.quarters()[0])
            if it.get("folder") or it["kind"] == "macro":
                d = U.dest_dir(it["kind"], it.get("folder"), it.get("quarter"))
                it["dest_dir"], it["proposed"] = str(d), U.next_name(d, it["base"]).name
        if "status" not in dict(kv.split("=", 1) for kv in args.kv) and it.get("status") in ("ask", "check", "skip") \
                and it.get("kind") in ("company", "sector", "macro"):
            it["status"] = "browser" if it.get("source") == "browser" else "planned"
        it.setdefault("notes", []).append("edited: " + " ".join(args.kv))
        P.save(pl); show({"daily": pl["daily"], "items": [it]})
    elif args.cmd == "apply":
        pl = P.load(args.plan)
        ids = {int(x) for x in args.ids.split(",")} if args.ids else None
        P.apply(pl, ids, args.include_ask)
        show(pl)
    elif args.cmd == "browser":
        pl = P.load(args.plan)
        for it in pl["items"]:
            if it.get("status") == "browser":
                print(f"[{it['id']}] {it.get('ticker') or it.get('name')}: {it['url']}  (daily excerpt p{it['pages']})")
                print("    JS (run in a signed-in ambitresearch.co dashboard tab; saves RS_<file>.pdf to Downloads, no Save As):")
                print("    " + FETCH_JS.replace("URL", it["url"]))
    elif args.cmd == "ingest":
        pl = P.load(args.plan)
        print(P.ingest(pl, args.id, args.file))
    elif args.cmd == "downloads":
        for f in P.recent_downloads(time.time() - args.minutes * 60):
            import pdfkit
            print(f"{time.strftime('%H:%M:%S', time.localtime(f.stat().st_mtime))}  {pdfkit.page_count(f):>3}p  {f}")
    elif args.cmd == "verify":
        pl = P.load(args.plan)
        for r in P.verify(pl):
            print(f"[{r[0]:>2}] {r[1]:8} {r[2]}  {r[3]}")
    elif args.cmd == "learn-aliases":
        print(U.learn_aliases())
    elif args.cmd == "refresh-universe":
        print(U.refresh_universe(), "rows")


if __name__ == "__main__":
    main()
