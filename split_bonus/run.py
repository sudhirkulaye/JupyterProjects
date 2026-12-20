"""Find bonus / split events and write the SQL that puts old prices on the new share basis.

    python run.py                      NSE events of the last LOOKBACK_DAYS (config.py, 120) + pending
                                       stock_split_probability rows -> BonusSplitIPO\\scripts\\<time>_split_bonus.sql
                                       and a report; AnalystViewTracker.xlsx changes listed, not written
    python run.py --excel-apply        also rescale AnalystViewTracker.xlsx (backup first; Excel must be closed)
    python run.py --yahoo-apply        also rescale the Yahoo WeeklyConsensus CSVs (backup in YahooConsensus\\Old)
    python run.py --since 2016-01-01   check events from that date (an audit of older history)
    python run.py --full-history       re-download NSE events from 2021 (done automatically the first time)
    python run.py --no-fetch           use the cached NSE events (nseindia.com unreachable)

Nothing here writes to MySQL: the script is run by hand in MySQL Workbench, on each laptop's database.
"""
import argparse
import math
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import config
import dbstate
import excel_adjust
import nse
import sqlgen
import yahoo_adjust

HERE = Path(__file__).resolve().parent


class Report:
    def __init__(self):
        self.lines = []

    def __call__(self, msg=""):
        print(msg)
        self.lines.extend(str(msg).split("\n"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", help="first ex-date to check (default: today - lookback_days)")
    ap.add_argument("--full-history", action="store_true")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--excel-apply", action="store_true", help="write AnalystViewTracker.xlsx")
    ap.add_argument("--yahoo-apply", action="store_true", help="write the WeeklyConsensus CSVs")
    ap.add_argument("--accept", action="append", default=[], metavar="SYMBOL:YYYY-MM-DD",
                    help="use NSE's ratio for this event even though the ex-date price gap points elsewhere "
                         "(after you checked it by hand); repeatable")
    ap.add_argument("--no-excel", action="store_true", help="skip the AnalystViewTracker.xlsx and WeeklyConsensus checks")
    args = ap.parse_args()

    log = Report()
    stamp = datetime.now()
    since = date.fromisoformat(args.since) if args.since else date.today() - timedelta(days=config.LOOKBACK_DAYS)

    # 1. NSE corporate actions
    if args.no_fetch:
        cached = nse.load_cache()
        log(f"NSE: using {len(cached)} cached rows ({config.EVENTS_CSV})")
    else:
        try:
            cached = nse.refresh(config.LOOKBACK_DAYS, full=args.full_history, log=log)
        except Exception as e:
            cached = nse.load_cache()
            log(f"NSE download failed ({e}); using {len(cached)} cached rows")
    all_events = nse.events(cached)
    others = nse.other_actions(cached)

    # 2. database state (read only)
    conn = dbstate.connect()
    cur = conn.cursor()
    cur.execute("SELECT DATABASE(), @@hostname")
    db_label = "database {} on {}".format(*cur.fetchone())
    uni = dbstate.universe(cur)
    ssp = dbstate.split_rows(cur)
    olds = dbstate.old_symbols(cur)
    window = [dict(e) for e in all_events if since.isoformat() <= e["ex_date"] <= date.today().isoformat()]
    log(f"{db_label}: {len(window)} NSE bonus/split events with ex-date {since} .. {date.today()}")

    todo, done, odd, matched = [], [], [], set()
    for ev in window:
        dbstate.check_event(cur, ev, uni, ssp)
        if f"{ev['symbol']}:{ev['ex_date']}".upper() in {a.upper() for a in args.accept} and "A" in ev \
                and ev["state"] not in ("pending", "done"):
            dbstate.accept_ratio(ev)                 # checked by hand: NSE's ratio stands
        ev["old_todo"] = dbstate.old_todo(cur, ev, olds.get(ev["symbol"], [])) if ev["state"] in ("pending", "done") else []
        if ev.get("D"):
            matched.add((ev["symbol"], ev["D"]))
        st = ev["state"]
        if st in ("pending", "done"):
            dbstate.count_secondary(cur, ev)
            row = ev.get("ssp")
            needs_flag = row is None or not row["processed"]
            if st == "pending" or ev["daily_todo"] or ev["reco_todo"] or needs_flag or ev["old_todo"]:
                todo.append(ev)
            else:
                done.append(ev)
        elif st not in ("no NSE prices", "upcoming"):
            odd.append(ev)
    upcoming = [e for e in all_events if e["ex_date"] > date.today().isoformat()]

    log("")
    log(f"TO FIX ({len(todo)}): prices / rows still on the old basis")
    for ev in todo:
        row = ev.get("ssp")
        flag = "no stock_split_probability row (added)" if row is None else \
            ("stock_split_probability marked YES" if row["processed"] else "stock_split_probability pending")
        parts = [f"NSE closes {'to scale' if ev['state'] == 'pending' else 'already adjusted'}",
                 f"daily_data_s {ev['daily_todo']} rows", f"stock_analyst_reco {ev['reco_todo']} rows", flag]
        if ev["state"] == "pending" and row and row["processed"]:
            parts.append(f"NOTE: marked '{row['note']}' but prices were never adjusted")
        if ev.get("nse_note"):
            parts.append(f"NSE text says '{ev['nse_note']}', the price gap fits '{ev['note']}': used that")
        if ev.get("accepted"):
            parts.append(f"accepted by hand (--accept): was '{ev['accepted']}'")
        if ev["old_todo"]:
            parts.append(f"history under the old symbol {', '.join(ev['old_todo'])} to scale")
        if not ev.get("ticker"):
            parts.append("not in stock_universe")
        log(f"  {ev['symbol']:<12} {ev['D']}  {ev['note']:<34} x{float(ev['mult']):.4g}  "
            f"ex-day move {ev['day_move']:+.1%}  | " + "; ".join(parts))
        if ev.get("ticker"):
            h = dbstate.holdings(cur, ev["ticker"])
            if h:
                log(f"  {'':<12} you hold it ({', '.join(h)}): quantity / rate are NOT changed by the script - check them")
    log(f"\nALREADY DONE ({len(done)}): " + ", ".join(f"{e['symbol']} {e['D']}" for e in done))
    if odd:
        log(f"\nCHECK BY HAND ({len(odd)}): NSE lists an action but the prices do not fit it")
        for ev in odd:
            extra = f" (ex-day move as traded {ev['raw_move']:+.1%})" if "raw_move" in ev else ""
            log(f"  {ev['symbol']:<12} {ev.get('D') or ev['ex_date']}  {ev['note']:<34} {ev['state']}{extra}")

    pending = [r for k, r in ssp.items() if not r["processed"] and k not in matched]
    recent = sorted([r for r in pending if r["date"] >= since], key=lambda r: r["date"], reverse=True)
    if recent:
        log(f"\nUNEXPLAINED DROPS ({len(recent)}): pending in stock_split_probability, no NSE bonus/split "
            f"(demerger, rights, ETF, or a real fall) - not changed")
        for r in recent:
            ratio = float(r["close"]) / float(r["prev"]) if r["prev"] else 0
            guess = dbstate.snap(ratio) if ratio > 0 else None
            g = f"looks like x{guess:.4g}" if guess else "no clean ratio"
            known = " [in stock_universe]" if r["ticker"].upper() in uni else ""
            near = [subj for ex, subj in others.get(r["ticker"].upper(), [])
                    if abs((date.fromisoformat(ex) - r["date"]).days) <= 7]
            nse_says = f"  NSE: {'; '.join(near)}" if near else ""
            log(f"  {r['ticker']:<12} {r['date']}  {ratio - 1:+.1%}  {g}{known}{nse_says}")
    older = len(pending) - len(recent)
    if older:
        log(f"  ({older} older pending stock_split_probability rows before {since}: run with --since to check them)")
    if upcoming:
        log(f"\nUPCOMING ({len(upcoming)}): " + ", ".join(f"{e['symbol']} {e['ex_date']} {e['note']}" for e in upcoming))

    # 3. SQL script
    config.SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    base = config.SCRIPTS_DIR / f"{stamp:%Y%m%d_%H%M}_split_bonus"
    if todo:
        sqlgen.write_script(base.with_suffix(".sql"), todo, log.lines[:], db_label)
        log(f"\nSQL script: {base.with_suffix('.sql')}")
    else:
        log("\nNothing to fix in the database: no SQL script written.")

    # 4. AnalystViewTracker.xlsx
    if not args.no_excel:   # AnalystViewTracker + WeeklyConsensus: rescaled on HPSpectre only, then copied
        log("")
        tick_of = {s: v[0].upper() for s, v in uni.items() if v[0]}
        symbol_of = {}
        for s, t in tick_of.items():
            if t not in symbol_of or s == t:   # prefer the symbol equal to the ticker
                symbol_of[t] = s
        in_sheets = excel_adjust.sheet_tickers()
        in_yahoo = yahoo_adjust.symbols()
        evs_all = [e for e in all_events if e["ex_date"] <= date.today().isoformat()
                   and (tick_of.get(e["symbol"], e["symbol"]) in in_sheets or e["symbol"] in in_yahoo)]
        syms = {e["symbol"] for e in evs_all}
        raw = dbstate.raw_closes(cur, syms, "2020-12-01", olds)
        by_ticker, by_symbol, skipped = {}, {}, []
        for e in evs_all:
            series = raw.get(e["symbol"])
            ex = date.fromisoformat(e["ex_date"])
            if not series:
                continue
            before = [x for x in series if x[0] < ex]
            after = [x for x in series if x[0] >= ex]
            if not before or not after:
                continue
            ratio = after[0][1] / before[-1][1]
            best = nse.choose(e.get("cands") or [(e["mult"], e["note"])], ratio)
            if best and best[0] != e["mult"]:
                e = dict(e, mult=best[0], note=best[1])
            move = ratio / float(e["mult"]) - 1
            if abs(move) > dbstate.MAX_DAY_MOVE:
                skipped.append(f"{e['symbol']} {e['ex_date']} {e['note']} (ex-day move {move:+.0%})")
                continue
            t = tick_of.get(e["symbol"], e["symbol"])
            by_ticker.setdefault(t, []).append((ex, float(e["mult"]), e["note"]))
            by_symbol.setdefault(e["symbol"], []).append((ex, float(e["mult"]), e["note"]))
        try:
            changes, bak = excel_adjust.run(by_ticker, raw, symbol_of, args.excel_apply, log=log)
            for sheet, r, t, d, kind, k, cum, detail in changes:
                if kind != "adjust" or len(changes) <= 60:
                    log(f"  {kind:<7} {sheet} row {r}: {t} {d} x{k:.4g}  {detail}")
            if not args.excel_apply and any(c[4] in ("adjust", "mark") for c in changes):
                log("  (not written: run with --excel-apply)")
            default = Path(r"C:\MyDocuments\03Business\05ResearchAndAnalysis\StockInvestments"
                           r"\QuarterResultsScreenerExcels\DBInsert\AnalystViewTracker.xlsx")
            if bak and excel_adjust.TRACKER_XLSX == default and any(c[0] == "AnalystsReco" for c in changes):
                ar = HERE.parent / "analyst_reco"
                if (ar / "run.py").exists():
                    subprocess.run([sys.executable, "run.py", "sort"], cwd=ar)
                    log("  analyst_reco: revision column refreshed (run.py sort)")
        except Exception as e:
            log(f"AnalystViewTracker.xlsx not checked: {e}")
        if skipped:
            log(f"  events left out of the file checks (price gap does not fit): {'; '.join(skipped[:15])}")

        # 5. Yahoo WeeklyConsensus CSVs
        log("")
        try:
            ych, ybak = yahoo_adjust.run(by_symbol, raw, args.yahoo_apply, log=log)
            for c in ych:
                if c[5] != "adjust" or len(ych) <= 40:
                    log(f"  {c[5]:<7} {c[0]} row {c[1]}: {c[2]} {c[3]} x{c[4]:.4g}  {c[6]}")
            if not args.yahoo_apply and any(c[5] == "adjust" for c in ych):
                log("  (not written: run with --yahoo-apply)")
        except Exception as e:
            log(f"WeeklyConsensus not checked: {e}")
    rep = base.with_name(base.name + "_report.txt")
    rep.write_text("\n".join(log.lines) + "\n", encoding="utf-8")
    print(f"report: {rep}")
    conn.close()


if __name__ == "__main__":
    main()
