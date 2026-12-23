"""Second script: demergers (factor = ex-date open / previous close, i.e. the price NSE's special pre-open session
found after the spin-off) and the TOUCHWOOD 1.5:1 bonus. Rights issues and UEL are left alone."""
import sys, pickle, math, fractions, datetime as dt
sys.path.insert(0, r"C:\MyDocuments\03Business\02workspace\JupyterProjects\split_bonus")
import config, dbstate, sqlgen

data = pickle.load(open("nse.pkl", "rb")); cls = pickle.load(open("cls.pkl", "rb"))
cur = dbstate.connect().cursor(); uni = dbstate.universe(cur)
q = lambda v: "'" + str(v).replace("'", "''") + "'"
Fs = lambda m: f"{m.numerator} / {m.denominator}"
todo, skipped = [], []
for r in cls:
    if not r["cat"].startswith("demerger"):
        continue
    nse = r.get("nse", "")
    t = r["sym"]
    if "Rights" in nse or t == "UEL":
        continue
    rows = data[t]; i = r["i"]; P, D = rows[i - 1], rows[i]
    cP, oD, cD = P[4], D[1], D[4]
    if t == "TOUCHWOOD":
        m = fractions.Fraction(2, 5); why = "Bonus 1.5:1 (3 new for 2 held): x0.4, NSE text '1.5:1' was not read by the tool"
        note = "Bonus 1.5:1"
    else:
        if oD <= 0:
            skipped.append((t, D[0], "no open price on the ex-date")); continue
        f = oD / cP
        intraday = cD / oD
        if abs(math.log(intraday)) > abs(math.log(f)) / 2 - 0.05:
            f = cD / cP
            why = f"Demerger: x{f:.4f} = ex-date close / previous close (the day's move is too large to separate)"
        else:
            why = f"Demerger: x{f:.4f} = ex-date open (price found after the spin-off) / previous close"
        m = fractions.Fraction(f).limit_denominator(100000)
        note = f"Demerger x{float(m):.4f}"
    todo.append(dict(sym=t, P=P[0], ex=D[0], m=m, cP=cP, cD=cD, why=why, note=note))

stamp = dt.datetime.now()
base = config.SCRIPTS_DIR / f"{stamp:%Y%m%d_%H%M}_demerger_adjust"
blocks, rep, parts = [], [], []
for k, e in enumerate(sorted(todo, key=lambda x: (x["ex"], x["sym"])), 1):
    s, P, D, m = e["sym"], e["P"], e["ex"], e["m"]; f = Fs(m)
    b = [f"-- [{k}] {s}  {e['why']}  ex {D}  closes before it x {float(m):.6f}"]
    # @a = stored close jump on the ex-date / factor: near 1 while the history is still unadjusted
    b.append(f"SET @a := (SELECT d.close_price / p.close_price / ({f}) FROM nse_price_history p, nse_price_history d "
             f"WHERE p.nse_ticker = {q(s)} AND p.date = '{P}' AND d.nse_ticker = {q(s)} AND d.date = '{D}');")
    b.append(f"SET @go := IF(@a > 0 AND ABS(LN(@a)) < ABS(LN(@a) + LN({f})), 1, 0);")
    tk, t5 = uni.get(s, (None, None))
    if t5:
        b.append(f"UPDATE daily_data_s a JOIN nse_price_history n ON n.nse_ticker = {q(s)} AND n.date = a.date SET a.cmp = a.cmp * {f} "
                 f"WHERE a.name = {q(t5)} AND a.date < '{D}' AND a.cmp > 0 AND n.close_price > 0 AND {sqlgen.row_test('a.cmp / n.close_price', m)};")
    if tk:
        near = f"(SELECT n.close_price FROM nse_price_history n WHERE n.nse_ticker = {q(s)} AND n.date <= r.date ORDER BY n.date DESC LIMIT 1)"
        b.append(f"UPDATE stock_analyst_reco r SET r.cmp = r.cmp * {f}, r.target = r.target * {f} WHERE r.ticker = {q(tk)} "
                 f"AND r.date < '{D}' AND r.cmp > 0 AND {sqlgen.row_test('r.cmp / ' + near, m)};")
    b.append(f"UPDATE nse_price_history SET close_price = close_price * {f}, open_price = open_price * {f}, high_price = high_price * {f}, "
             f"low_price = low_price * {f}, last_price = last_price * {f} WHERE nse_ticker = {q(s)} AND date < '{D}' AND @go = 1;")
    b.append(f"INSERT IGNORE INTO stock_split_probability (ticker, date, close_price, previous_close_price, day_percent_change, is_processed, note) "
             f"VALUES ({q(s)}, '{D}', {e['cD']:.3f}, {e['cP']:.3f}, {e['cD']/e['cP']-1:.4f}, 'NO', '');")
    b.append(f"UPDATE stock_split_probability SET is_processed = 'YES', note = {q(e['note'][:50])} WHERE ticker = {q(s)} AND date = '{D}' AND is_processed <> 'YES';")
    blocks.append("\n".join(b) + "\n")
    n_before = sum(1 for r in data[s] if r[0] < D)
    rep.append(f"| {s} | {D} | {P} | {e['cP']:,.2f} | {e['cP']*float(m):,.2f} | {e['cD']:,.2f} | {e['why']}; {n_before} closes before {D} |")
    parts.append(f"SELECT {q(s)} AS symbol, '{D}' AS ex_date, {float(m):.6f} AS factor, (SELECT d.close_price / p.close_price FROM nse_price_history p, "
                 f"nse_price_history d WHERE p.nse_ticker = {q(s)} AND p.date = '{P}' AND d.nse_ticker = {q(s)} AND d.date = '{D}') AS jump")
check = ("SELECT c.*, CASE WHEN ABS(LN(c.jump)) < ABS(LN(c.jump) - LN(c.factor)) THEN 'adjusted' ELSE 'NOT adjusted' END AS status FROM (\n  "
         + "\n  UNION ALL ".join(parts) + "\n) c ORDER BY status, ex_date;")
head = [f"-- Demerger adjustments (+ TOUCHWOOD 1.5:1 bonus), generated {stamp:%Y-%m-%d %H:%M} by Claude from a read-only scan on HPSpectre.",
        "-- Every close (and open/high/low/last) before the ex-date is scaled by the demerger factor; daily_data_s and",
        "-- stock_analyst_reco rows on the old basis move too. Rights issues and UEL are not touched (see the report).",
        "-- Safe to run twice: each event runs only while the stored close still drops by the factor on the ex-date.",
        "-- Works before or after 20261223_1021_price_history_cleanup.sql (they touch different events).",
        "-- 1. Run the SELECT: 'NOT adjusted' rows are what this fixes.  2. Run everything between /* sql updates and",
        "--    sql updates */.  3. Run the SELECT again: all 'adjusted'.  Run it on HP and on Redmi.", ""]
body = ["/* sql updates", "SET SQL_SAFE_UPDATES = 0;", "START TRANSACTION;", ""] + blocks + ["COMMIT;", "sql updates */", ""]
base.with_suffix(".sql").write_text("\n".join(head + [check, ""] + body).replace("\n", "\r\n"), encoding="utf-8", newline="")
R = [f"# Demerger adjustments ({stamp:%d %b %Y})", "",
     "SQL: `" + base.name + ".sql`. Nothing was run on the database. Old/new close = the day before the ex-date.",
     "Factor: the ex-date open divided by the previous close. NSE's special pre-open session sets that open after the",
     "spin-off, so the rest of the day's move stays as a real move. Where the day's move was too large to separate,",
     "the close is used instead (said in the reason).", "",
     "| Stock | Ex-date | Day before | Old close | New close | Ex-date close | Reason |", "|---|---|---|---:|---:|---:|---|"] + rep
R += ["", "## Not changed", "",
      "- 15 rights issues, as agreed.",
      "- UEL (Ujaas Energy) 2024-05-27, +267%: not a demerger drop. UEL was relisted in the BE (trade-for-trade) series on",
      "  2024-04-16 and traded only on scattered days at a single price, mostly on the circuit. Its demerger record date was",
      "  2024-05-22. Trading resumed on 2024-05-27 at 153-161 after the 43.80 close on 2024-05-21, then it rose about 5% a",
      "  day (168.95, 177.35, 186.20...). The jump is the restructured company's price discovery, not a wrong price, and an",
      "  adjustment would make the history less true, so I left it."]
R += [f"- {t} {d}: {w}" for t, d, w in skipped]
(base.parent / (base.name + "_report.md")).write_text("\n".join(R) + "\n", encoding="utf-8")
print(base.with_suffix(".sql"), len(todo), "events", skipped)
