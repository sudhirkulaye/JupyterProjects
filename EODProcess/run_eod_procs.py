"""
2. Run the EOD procedures directly in MySQL (what was done in Workbench):
   patches, call ap_process_eod(), show log_table, check the result, truncate log_table.

Since 20261209 ap_process_eod runs as one transaction: on any MySQL error it rolls back (the site keeps the
previous EOD figures), writes 'ap_process_eod: FAILED in <step>: <error>' to log_table and raises the error here.
This program then shows log_table, keeps it, and exits with code 1 so 2_RunEODProcs.bat prints FAILED.
"""
import datetime as dt

import pymysql

from eod_common import ask, db_connect, eod_date, heading, load_config, log, query, run, show_data_status

PRE_EOD_SQL = [
    "SET SQL_SAFE_UPDATES = 0",
    "UPDATE user SET active = 1 WHERE email IN ('admin', 'sudhirkulaye', 'sudhir.kulaye@gmail.com')",
    # Report Download patch
    "UPDATE portfolio_holdings SET rate = '1', total_cost = '1', net_rate = '1', cmp = '1', market_value = '1' "
    "WHERE ticker = 'MOSL_CASH' AND total_cost = 0 AND rate = 0 AND net_rate = 0 AND market_value = 0",
    # Download data patch
    "UPDATE benchmark_twrr_monthly SET returns_fin_year = 0.0000 WHERE returns_fin_year > 1000",
]

# Stocks in today's Screener list whose price could not be found, or whose last price is old
# (ticker change not mapped, suspended, delisted). Their returns show as "-" on the site.
NO_PRICE_SQL = """
SELECT m.ticker, m.CMP
FROM   stock_price_movement m
       JOIN daily_data_s d ON d.name = m.ticker AND d.date = %s
WHERE  m.CMP = 0 OR m.return_1D IS NULL
ORDER BY m.ticker
"""


def show_log_table(conn):
    rows = query(conn, "SELECT * FROM log_table")
    log(f"log_table ({len(rows)} rows):")
    for r in rows:
        log("  " + " | ".join(str(c) for c in r))
    return rows


def check_after_eod(conn, d):
    """Checks that do not fail the run; they print things to act on."""
    today = query(conn, "SELECT date_today FROM setup_dates")[0][0]
    if today != d:
        log(f"WARNING: setup_dates.date_today is {today}, expected {d}.")
    rows = query(conn, NO_PRICE_SQL, (d,))
    if rows:
        log(f"NOTE: {len(rows)} stock(s) in today's Screener list have no current NSE/BSE price, so their returns "
            f"show as '-' (ticker change not mapped yet, suspended or delisted). "
            f"See sql/queries/name_or_ticker_change.sql:")
        for t, cmp in rows:
            log(f"  {t:<15} " + ("no price found" if not cmp else f"last price {cmp} is more than 7 days old"))


def main():
    cfg = load_config()
    conn = db_connect(cfg)
    d = eod_date(conn)

    heading(f"EOD PROCEDURES - data in the database (EOD date = latest NSE date {d})")
    ok = show_data_status(conn, expected=d, with_index=False)
    if not ok:
        log(f"\nWARNING: not all data is at {d}. Run the upload first, unless this is expected.")
    if not ask(f"\nRun EOD procedures for {d}?", "y" if ok else "n"):
        return

    old = query(conn, "SELECT COUNT(1) FROM log_table")[0][0]
    if old:
        log(f"\n(log_table already has {old} rows from an earlier run; they are shown below too)")

    log("")
    start = dt.datetime.now()
    try:
        with conn.cursor() as cur:
            for sql in PRE_EOD_SQL:
                n = cur.execute(sql)
                log(f"  {n:>5} rows  {sql[:95]}")
            log(f"  call ap_process_eod()  started {start:%H:%M:%S} ... (several minutes)")
            cur.execute("call ap_process_eod()")
            while cur.nextset():
                pass
    except pymysql.MySQLError as e:
        log(f"\n*** EOD FAILED after {str(dt.datetime.now() - start).split('.')[0]} ***")
        log(f"MySQL error: {e}\n")
        rows = show_log_table(conn)
        if any("ap_process_eod: FAILED" in str(r[1]) for r in rows):
            log("\nThis run's EOD changes were rolled back: the site still shows the previous EOD.")
            log("Fix the cause and run 2_RunEODProcs.bat again.")
        else:
            log("\nThe last 'Begin' in log_table above is the step that failed.")
        log("log_table NOT truncated, so you can look at it in Workbench.")
        conn.close()
        raise SystemExit("EOD FAILED")

    log(f"  finished {dt.datetime.now():%H:%M:%S} (took {str(dt.datetime.now() - start).split('.')[0]})\n")
    rows = show_log_table(conn)
    if not any("ap_process_eod: End" in str(r[1]) for r in rows):
        log("\n*** 'ap_process_eod: End' is missing from log_table - check it. log_table NOT truncated. ***")
        conn.close()
        raise SystemExit("EOD FAILED")

    log("\nEOD procedures completed successfully.")
    query(conn, "TRUNCATE TABLE log_table")
    log("log_table truncated (rows kept in this log file).\n")
    check_after_eod(conn, d)
    conn.close()


if __name__ == "__main__":
    run(main, "eod_procs")
