"""Daily / results-day delta: what is new since the last run, ranked by relevance to the book.

New items: Insight rows (by Excel row number per sheet), broker reports (AnalystViewTracker events), results
declared (ResultTracker dates), company / sector / macro PDFs (file time). Each stock item is tagged BOOK (open call),
WATCH (watchlist.csv) or OTHER. Claude reads BOOK first (thesis check), then WATCH, then skims OTHER for new ideas.
"""
from datetime import datetime

import pandas as pd

import book as B
import data as D
import qconfig as Q


def _new_pdfs(root, since):
    out = []
    for p in root.rglob("*.pdf"):
        try:
            m = datetime.fromtimestamp(p.stat().st_mtime)
        except OSError:
            continue
        if m > since:
            out.append(dict(path=str(p), name=p.name, modified=m))
    return pd.DataFrame(out)


def watchlist():
    p = Q.OUT / "watchlist.csv"
    if p.exists():
        return set(pd.read_csv(p)["symbol"].astype(str))
    return set()


def run(since=None):
    since = pd.Timestamp(since or D.get_state("last_delta", "2026-12-18"))
    log = B.load_log()
    open_syms = set(log.loc[log["closed_date"].isna(), "symbol"].astype(str)) if len(log) else set()
    watch = watchlist()
    items = []

    ins = D.load_insight()
    last_rows = D.get_state("insight_last_row", {})
    for b, g in ins.groupby("broker"):
        lr = last_rows.get(b)
        new = g[g["row"] > lr] if lr else g[g["date"] > since]
        for r in new.itertuples():
            items.append(dict(source="INSIGHT", broker=b, ticker=r.ticker, date=r.date, ref=f"{b} row {r.row}",
                              text=str(r.theme)[:300]))
    ev = D.broker_events(fresh=True)
    for r in ev[ev["date"] > since].itertuples():
        items.append(dict(source="REPORT", broker=r.broker, ticker=r.ticker, date=r.date, ref=r.report_file,
                          text=f"{r.reco} TP {r.tp} (chg {r.tp_chg:+.1%}) EPS rev {r.eps_rev:+.1%} analyst {r.lead_analyst}"
                          f"{' [NEW ANALYST]' if r.analyst_change else ''}" if pd.notna(r.tp_chg) and pd.notna(r.eps_rev)
                          else f"{r.reco} TP {r.tp} analyst {r.lead_analyst}"))
    try:
        rd = D.result_dates()
        for r in rd[rd["result_date"] > since].itertuples():
            items.append(dict(source="RESULT", broker="", ticker=r.ticker, date=r.result_date, ref=r.quarter, text=""))
    except Exception as e:
        print(f"  result dates skipped: {e}")
    for root, kind in ((Q.COMPANY_PDF, "PDF_COMPANY"), (Q.SECTOR_PDF, "PDF_SECTOR"), (Q.MACRO_PDF, "PDF_MACRO")):
        for r in _new_pdfs(root, since).itertuples():
            tick = r.name.split("_")[1] if kind == "PDF_COMPANY" and r.name.count("_") >= 2 else ""
            items.append(dict(source=kind, broker=r.name.rsplit("_", 1)[-1].split(".")[0], ticker=tick,
                              date=r.modified, ref=r.path, text=r.name))
    d = pd.DataFrame(items)
    if len(d):
        d["scope"] = d["ticker"].map(lambda t: "BOOK" if t in open_syms else ("WATCH" if t in watch else "OTHER"))
        order = {"BOOK": 0, "WATCH": 1, "OTHER": 2}
        d = d.sort_values(["scope", "ticker", "date"], key=lambda s: s.map(order) if s.name == "scope" else s)
    tag = datetime.now().strftime("%Y%m%d")
    p = Q.SCREENS / f"{tag}_delta.csv"
    d.to_csv(p, index=False, date_format="%Y-%m-%d %H:%M")
    D.save_state(last_delta=datetime.now().strftime("%Y-%m-%d %H:%M"),
                 insight_last_row={b: int(g["row"].max()) for b, g in ins.groupby("broker")})
    return d, p
