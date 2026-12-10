"""
3. Index processing for NIFTY, BSE MidCap, BSE SmallCap:
   checks index data is at the EOD date (offers to re-download/re-upload what is missing),
   then computes index statistics and updates ResultTracker.xlsx (same as /admin/computeindexstat),
   and finally tells the site to drop its in-memory copies (/admin/clearcaches) so it shows this EOD.
"""
import datetime as dt
import os

import requests

from eod_common import (INDEX_DIR, RESULT_TRACKER, Site, ask, db_connect, eod_date, heading, index_dates,
                        load_config, log, mark, prompt, query, run)


def show_index(conn, d):
    dates = index_dates(conn)
    for t, x in dates.items():
        log(f"  {t:<12} {str(x):<12} {mark(x, d)}")
    return all(x == d for x in dates.values())


def retry_missing(conn, site, d):
    """Re-download NIFTY from NSE / re-upload BSE files from IndexData for the missing indices."""
    dates = index_dates(conn)
    if dates["NIFTY"] != d and ask("Download NIFTY again from NSE now?"):
        log("  " + site.post("/admin/downloadandsavenseindexdatastatus", {"indexProcessDate": d.isoformat()}))
    if dates["BSEMidCap"] != d or dates["BSESmallCap"] != d:
        ymd = d.strftime("%Y%m%d")
        files = [INDEX_DIR / f"{ymd}_BSEMidCap.csv", INDEX_DIR / f"{ymd}_BSESmallCap.csv"]
        missing = [f.name for f in files if not f.exists()]
        if missing:
            log(f"  BSE index file(s) not in IndexData yet: {', '.join(missing)}")
        elif ask("Upload BSE MidCap / SmallCap files again?"):
            log("  " + site.post("/admin/uploadbseindexdatastatus", {"indexProcessDate": d.isoformat()}))


def result_tracker_is_open():
    if not RESULT_TRACKER.exists():
        return False
    try:
        with open(RESULT_TRACKER, "r+b"):
            return False
    except PermissionError:
        return True


def main():
    cfg = load_config()
    conn = db_connect(cfg)
    site = Site(cfg)
    d = eod_date(conn)

    heading(f"INDEX PROCESSING - index data vs EOD date {d}")
    while not show_index(conn, d):
        log("\nSome index data is missing (site down, or file not available yet).")
        retry_missing(conn, site, d)
        log("")
        if not ask("Check again?"):
            log("Stopped: run this again once the index data is available.")
            return

    log("\nAll three indices are up to date.")
    while result_tracker_is_open():
        prompt(f"\nResultTracker.xlsx is open in Excel - close it, then press Enter.\n  ({RESULT_TRACKER})")
    log("\nThis also rewrites ResultTracker.xlsx - keep it closed until this finishes.")
    if not ask("Run index processing now?"):
        return

    before = os.path.getmtime(RESULT_TRACKER) if RESULT_TRACKER.exists() else None
    log("Computing index statistics and updating ResultTracker... (a minute or two)")
    msg = site.post("/admin/computeindexstatstatus", {"confirmation": "Yes"})
    log(f"  Site says: {msg}")

    # The site always says it worked, so check for ourselves.
    heading("RESULT")
    ok = True
    for t, x in query(conn, "SELECT ticker, last_updated FROM index_statistics ORDER BY ticker"):
        log(f"  index_statistics {t:<12} last_updated {x}  {mark(x, d)}")
        ok &= x == d
    after = os.path.getmtime(RESULT_TRACKER) if RESULT_TRACKER.exists() else None
    if after and after != before:
        log(f"  ResultTracker.xlsx updated at {dt.datetime.fromtimestamp(after):%H:%M:%S}")
    else:
        ok = False
        log("  ResultTracker.xlsx was NOT updated (was it open? check the site log).")
    log("\nIndex processing completed." if ok else "\n*** Something did not update - see above. ***")
    refresh_site(site)
    conn.close()


def refresh_site(site):
    """Make the site drop what it keeps in memory (stock list 1D/1W/... returns, MF stats, index returns),
    so it shows this EOD without a restart."""
    try:
        log(f"\nSite memory refreshed: {site.post('/admin/clearcaches', timeout=60)}")
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            log("\nThis site version cannot refresh its memory yet (needs the jar from 20261210 or later): "
                "restart the site to see the new EOD on the stock list, MF and index return pages.")
        else:
            log(f"\nCould not refresh the site's memory ({e}): restart the site to see the new EOD everywhere.")


if __name__ == "__main__":
    run(main, "index")
