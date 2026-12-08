"""
2. Run the EOD procedures directly in MySQL (what was done in Workbench):
   patches, call ap_process_eod(), show log_table, truncate it.
Any MySQL error stops the run and is shown together with log_table (which shows the last step reached).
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


def show_log_table(conn):
    rows = query(conn, "SELECT * FROM log_table")
    log(f"log_table ({len(rows)} rows):")
    for r in rows:
        log("  " + " | ".join(str(c) for c in r))
    return rows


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
        log(f"\n*** EOD FAILED after {dt.datetime.now() - start} ***")
        log(f"MySQL error: {e}")
        log("The last 'Begin' in log_table below is the step that failed.\n")
        show_log_table(conn)
        log("\nlog_table NOT truncated, so you can look at it in Workbench.")
        return

    log(f"  finished {dt.datetime.now():%H:%M:%S} (took {str(dt.datetime.now() - start).split('.')[0]})\n")
    rows = show_log_table(conn)
    if any("ap_process_eod: End" in str(r[1]) for r in rows):
        log("\nEOD procedures completed successfully.")
        query(conn, "TRUNCATE TABLE log_table")
        log("log_table truncated (rows kept in this log file).")
    else:
        log("\n*** 'ap_process_eod: End' is missing from log_table - check it. log_table NOT truncated. ***")
    conn.close()


if __name__ == "__main__":
    run(main, "eod_procs")
