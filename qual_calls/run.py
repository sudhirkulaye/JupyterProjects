"""Qualitative calls - command line.

python run.py monthly [--date YYYY-MM-DD]   refresh + analysts + screen + score  (after quant_calls monthly)
python run.py daily                         refresh + delta + score             (results-season days)
python run.py weekly                        refresh + analysts + screen + delta + score (end of results season)
python run.py analysts                      rebuild the analyst-by-name scorecard and coverage map
python run.py screen  [--date ...]          shortlist only
python run.py delta   [--since ...]         what is new since the last run
python run.py score   [--date ...]          mark the call book to market, write current_calls / scorecard
python run.py refresh-quant                 run quant_calls `prepare` first (rebuilds prices/consensus caches)

Python prepares facts; Claude reads, judges and writes the calls, thesis packs and memo (see FRAMEWORK.md in
QualCalls). Nothing here writes to a source file.
"""
import argparse
import subprocess
import sys

import qconfig as Q


def log(m):
    print(f"[qual] {m}", flush=True)


def refresh_quant():
    log("quant_calls prepare (prices, consensus, broker events, results) ...")
    subprocess.run([sys.executable, "run.py", "prepare"], cwd=Q.QUANT_CODE, check=True)


def do_analysts():
    import analysts as A
    import data as D
    ev = D.broker_events(fresh=True)
    sc, cov = A.scorecard(ev)
    log(f"analyst scorecard: {len(sc)} analysts, {int(cov['changed'].sum())} stock-broker coverage changes")
    import trail as T
    t, d, s, ib = T.run(ev)
    log(f"estimate trail: {len(t)} reports; FY26 direction: {len(s)} analysts; Insight rows tagged by analyst: "
        f"{int(ib['analyst'].notna().sum())}/{len(ib)}")


def do_screen(date=None):
    import data as D
    import screen as S
    px = D.prices(top_up=True)
    out = S.snapshot(asof=date, px=px)
    p = S.write(out)
    log(f"shortlist: {len(out)} stocks -> {p}")
    return out


def do_delta(since=None):
    import delta
    d, p = delta.run(since)
    log(f"delta: {len(d)} new items -> {p}")
    if len(d):
        print(d.groupby(["scope", "source"]).size().to_string())


def do_score(date=None):
    import book as B
    import data as D
    log_ = B.load_log()
    if len(log_) == 0:
        log("no calls yet")
        B.write_outputs(log_, log_)
        return
    sc, cur = B.score(log_, B.load_actions(), D.prices(top_up=True), D.nifty(), asof=date)
    B.write_outputs(sc, cur, B.load_est())
    flags = cur[cur.get("review_flag", "") == "REVIEW_15"] if len(cur) else cur
    log(f"scored {len(sc)} calls; open {int((sc['outcome'] == 'OPEN').sum())}; review flags {len(flags)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--date")
    ap.add_argument("--since")
    a = ap.parse_args()
    if a.cmd == "refresh-quant":
        refresh_quant()
    elif a.cmd == "analysts":
        do_analysts()
    elif a.cmd == "screen":
        do_screen(a.date)
    elif a.cmd == "delta":
        do_delta(a.since)
    elif a.cmd == "score":
        do_score(a.date)
    elif a.cmd == "monthly":
        do_analysts(); do_screen(a.date); do_score(a.date)
    elif a.cmd == "weekly":
        do_analysts(); do_screen(a.date); do_delta(a.since); do_score(a.date)
    elif a.cmd == "daily":
        do_delta(a.since); do_score(a.date)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
