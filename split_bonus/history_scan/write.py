import sys, pickle, math, re, collections, datetime as dt
sys.path.insert(0, r"C:\MyDocuments\03Business\02workspace\JupyterProjects\split_bonus")
import config

g = pickle.load(open("gen.pkl", "rb"))
cls = pickle.load(open("cls.pkl", "rb"))
fixes, rej = pickle.load(open("rowfix.pkl", "rb"))
stamp = dt.datetime.now()
base = config.SCRIPTS_DIR / f"{stamp:%Y%m%d_%H%M}_price_history_cleanup"
q = lambda v: "'" + str(v).replace("'", "''") + "'"
done_ev = {(e["sym"], e["ex"]) for e in g["todo"]}

parts = []
for e in sorted(g["todo"], key=lambda x: (x["ex"], x["sym"])):
    m = float(e["m"])
    parts.append(f"SELECT {q(e['sym'])} AS symbol, '{e['ex']}' AS ex_date, {m:.6f} AS ratio, "
                 f"(SELECT d.close_price / p.close_price FROM nse_price_history p, nse_price_history d "
                 f"WHERE p.nse_ticker = {q(e['sym'])} AND p.date = '{e['P']}' AND d.nse_ticker = {q(e['sym'])} "
                 f"AND d.date = '{e['ex']}') AS jump")
evcheck = ("SELECT c.*, CASE WHEN ABS(LN(c.jump)) < ABS(LN(c.jump) - LN(c.ratio)) THEN 'adjusted' "
           "ELSE 'NOT adjusted' END AS status FROM (\n  " + "\n  UNION ALL ".join(parts) + "\n) c ORDER BY status, ex_date;")
rowcheck = ("SELECT COUNT(*) AS wrong_rows_left FROM nse_price_history WHERE " +
            " OR ".join(f"(nse_ticker = {q(t)} AND date = '{d}' AND close_price = {c:.3f})"
                        for t, d, c, n, why in g["rep_rows"]) + ";")
head = [f"-- NSE price history cleanup, generated {stamp:%Y-%m-%d %H:%M} by Claude from a read-only scan of every stock on HPSpectre.",
        "-- Fixes: (1) single rows / short stretches stored at the wrong price level (mostly month-end rows still at the",
        "-- pre-split price), (2) NSE bonuses/splits whose earlier closes were never adjusted, (3) ETF unit splits, (4) CAPLIPOINT 2016.",
        "-- Demergers and anything uncertain are NOT changed: see the _report.md next to this file.",
        "-- Safe to run twice: a row is changed only while its close still equals the old wrong value; an event only while",
        "-- the close still jumps by the ratio on the ex-date (after the fix the jump is just the day's move).",
        "-- open/high/low/last move with close; traded quantity is not changed (same as the earlier catch-up).",
        "-- 1. Run the two SELECTs: rows left and events 'NOT adjusted'.  2. Run everything between /* sql updates and",
        "--    sql updates */.  3. Run the SELECTs again: 0 rows left, every event 'adjusted'.  Run it on HP and on Redmi.", ""]
body = (["/* sql updates", "SET SQL_SAFE_UPDATES = 0;", "START TRANSACTION;", "", "-- (1) rows at the wrong price level"]
        + [s for s in g["stmts"] if s.startswith("UPDATE nse_price_history SET low_price")]
        + ["", "-- (2)-(4) splits / bonuses never adjusted"]
        + [s + "\n" for s in g["stmts"] if s.startswith("-- [")]
        + ["COMMIT;", "sql updates */", ""])
text = "\n".join(head + [rowcheck, "", evcheck, ""] + body)
base.with_suffix(".sql").write_text(text.replace("\n", "\r\n"), encoding="utf-8", newline="")

R = [f"# NSE price history cleanup ({stamp:%d %b %Y})", "",
     f"Scan: every stock in nse_price_history (4,483 symbols, 4.6 M rows since 2015-11-27), one-day close moves "
     f"beyond -32% / +45%: {len(cls)} moves.",
     "SQL: `" + base.name + ".sql` (safe to run twice; run on HP and Redmi). Nothing was run on the database.", ""]
R += ["## 1. Rows at the wrong price level - fixed",
      f"{len(g['rep_rows'])} rows. Old close = stored now, new close = after the script.", "",
      "| Stock | Date | Old close | New close | Reason |", "|---|---|---:|---:|---|"]
R += [f"| {t} | {d} | {c:,.2f} | {n:,.2f} | {w} |" for t, d, c, n, w in g["rep_rows"]]
R += ["", "## 2. Splits / bonuses never adjusted - fixed",
      "All closes (and open/high/low) before the ex-date are scaled; the row shown is the last day before it.", "",
      "| Stock | Day before ex-date | Old close | New close | Reason |", "|---|---|---:|---:|---|"]
R += [f"| {t} | {d} | {c:,.2f} | {n:,.2f} | {w} |" for t, d, c, n, w in g["rep_ev"]]
dm = [r for r in cls if r["cat"].startswith("demerger")]
R += ["", "## 3. Demergers and other NSE actions - NOT changed, your call",
      "For a demerger the drop is the value that moved to the new company. Adjusting scales the history by",
      "(1 - demerged share). Tell me which ones to adjust and I will add them.", "",
      "| Stock | Date | Close before | Close on the day | Move | NSE says |", "|---|---|---:|---:|---:|---|"]
R += [f"| {r['sym']} | {r['date']} | {r['c0']:,.2f} | {r['c']:,.2f} | {r['jump']-1:+.0%} | {r.get('nse','')[:90]} |" for r in dm]
REAL = {"YESBANK", "IDEA", "ZEEL", "POLICYBZR"}
un = [r for r in cls if r["cat"] == "unexplained" and (r["sym"], r["date"]) not in done_ev
      and "-RE" not in r["sym"] and r["c0"] >= 1 and r["sym"] not in REAL]
R += ["", "## 4. Big moves with no NSE record - NOT changed, check by hand",
      "Could be a missing bonus/split, a demerger, bad data or a real move. 'Looks like' is the clean ratio nearest the move.", "",
      "| Stock | Date | Close before | Close on the day | Move | Looks like |", "|---|---|---:|---:|---:|---|"]
R += [f"| {r['sym']} | {r['date']} | {r['c0']:,.2f} | {r['c']:,.2f} | {r['jump']-1:+.0%} | "
      f"{('x%.4g' % r['snap']) if r.get('snap') else '-'} |" for r in un]
pen = sum(1 for r in cls if r["cat"] == "unexplained" and ("-RE" in r["sym"] or r["c0"] < 1))
R += ["", "## 5. Kept as real moves",
      f"YESBANK, IDEA, ZEEL, POLICYBZR (as you said), plus {pen} moves in rights entitlements (-RE) and sub-Rs 1 penny stocks (tick noise).", ""]
gaps = collections.Counter((r["prevdate"], r["date"]) for r in cls if r["cat"] == "data gap")
R += ["## 6. Data gaps - nothing to fix",
      f"{sum(gaps.values())} of the moves are across missing data (more than 20 days without a row), so they are the price "
      "change over the gap, not a wrong price.",
      "Example: ABBOTINDIA, ATUL, JUBLFOOD, UBL, WHIRLPOOL, BLUEDART have no rows from 2016-11-25 to 2018-11-21, "
      "so 2018-11-21 shows two years of movement in one step.",
      "Biggest gaps (number of stocks): " + ", ".join(f"{a} -> {b} ({n})" for (a, b), n in gaps.most_common(6)), ""]
if g["check"]:
    R += ["## 7. NSE bonuses/splits left out (prices do not fit cleanly)", ""] + [f"- {s} {d} {n}: {w}" for s, d, n, w in g["check"]]
(base.parent / (base.name + "_report.md")).write_text("\n".join(R) + "\n", encoding="utf-8")
print(base.with_suffix(".sql"))
print(len(dm), "demergers", len(un), "check by hand")
