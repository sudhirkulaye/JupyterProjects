"""Print a reading dossier for one or more stocks (the starting point of a deep dive).

python dossier.py TICKER [TICKER ...] [--rows 3]

Sections: price context; every MOSL/AMBIT report (reco, TP, EPS FY1-FY3, analyst, change); consensus by fiscal
year (now vs 13 weeks ago); last 8 quarters (sales, OPM, PAT, YoY); results dates; the latest Insight rows in full
(Sudhir's critical factors); available PDFs and KnowledgeBase extracts.
"""
import argparse

import numpy as np
import pandas as pd

import analysts as A
import data as D
import qconfig as Q


def dossier(t, rows=3, px=None, ev=None, ins=None):
    out = []
    p = lambda s="": out.append(str(s))
    px = D.prices(top_up=False) if px is None else px
    s = px[px["ticker"] == t].set_index("date")["close"].sort_index()
    p(f"################ {t}")
    if len(s):
        last = s.iloc[-1]
        p(f"Price {last:.1f} on {s.index[-1]:%d-%b-%Y} | 1m {last / s.iloc[-22] - 1:+.1%} | 3m {last / s.iloc[-64] - 1:+.1%} | "
          f"6m {last / s.iloc[-127] - 1:+.1%} | 1y {last / s.iloc[-250] - 1:+.1%} | 52w H/L {s.iloc[-250:].max():.0f}/{s.iloc[-250:].min():.0f}"
          if len(s) > 250 else f"Price {last:.1f}")
    ev = D.broker_events(fresh=False) if ev is None else ev
    e = A.normalise_names(ev[(ev["ticker"] == t) & (ev["lead_analyst"].fillna("") != "")]).sort_values("date")
    p("-- broker reports (all brokers)")
    for r in e.itertuples():
        p(f"{r.date:%d-%b-%y} {r.broker:5s} {str(r.reco):8s} TP {r.tp:>8.0f} px {r.price:>8.0f} FY0={int(r.fy0) if r.fy0 == r.fy0 else '?'} "
          f"EPS y1/y2/y3 {r.eps_y1}/{r.eps_y2}/{r.eps_y3} rev y1/y2 {r.rev_y1}/{r.rev_y2} mgn {r.mgn_y1}/{r.mgn_y2} "
          f"| {r.fwd_multiple} | {r.lead_analyst}{' [NEW]' if r.analyst_change else ''}")
    c = D.consensus_by_fy()
    c = c[c["ticker"] == t].sort_values("date")
    if len(c):
        p("-- consensus (Yahoo) by FY: latest vs ~13w ago")
        for fy, g in c.groupby("fy"):
            g0 = g[g["date"] <= g["date"].max() - pd.Timedelta(weeks=13)]
            a, b = g.iloc[-1], (g0.iloc[-1] if len(g0) else None)
            p(f"{fy}: EPS {a['eps']} (range {a['eps_min']}-{a['eps_max']}, n={a['n']}) TP {a['tp']}"
              + (f" | 13w ago EPS {b['eps']} TP {b['tp']}" if b is not None else ""))
    f = D.fundamentals()
    f = f[f["ticker"] == t].sort_values("qdate").tail(8)
    if len(f):
        p("-- quarters (Rs cr): sales / OPM / PAT / sales YoY / PAT YoY")
        for r in f.itertuples():
            p(f"{r.qdate:%b-%y} {r.sales:>9.0f} {r.opm:6.1%} {r.pat:>8.0f} {r.sales_yoy:+7.1%} {r.pat_yoy:+7.1%}")
    ins = D.load_insight() if ins is None else ins
    ii = ins[ins["ticker"] == t].sort_values("date").tail(rows * 2)
    p("-- Insight rows (latest)")
    for r in ii.itertuples():
        p(f"[{r.broker} {r.date:%d-%b-%y} row {r.row}] {r.theme}\n   FACTORS: {r.factors}")
    pdfs = sorted(Q.COMPANY_PDF.rglob(f"*_{t}_*.pdf"))[-6:]
    p("-- PDFs: " + "; ".join(x.name for x in pdfs))
    kb = sorted(Q.KB_TXT.glob(f"*_{t}_*.txt"))
    if kb:
        p("-- KB extracts: " + "; ".join(x.name for x in kb))
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--rows", type=int, default=2)
    a = ap.parse_args()
    px, ev, ins = D.prices(top_up=False), D.broker_events(fresh=False), D.load_insight()
    for t in a.tickers:
        print(dossier(t.upper(), a.rows, px, ev, ins))
        print()
