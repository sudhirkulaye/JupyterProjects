"""
1. Upload daily data for the next trading date:
   NSE/BSE bhav, MF NAV, Screener, BSE MidCap/SmallCap files, NIFTY index (downloaded from NSE),
   plus that date's MOSL files (transactions / cash positions), if there are any.
Same as /admin/oneclickupload + /admin/uploadmosltxn, then shows dates and row counts from the database.
"""
import datetime as dt
import re

from eod_common import (BSE_DIR, INDEX_DIR, MF_DIR, MOSL_DIR, NSE_DIR, SCREENER_DIR, Site, ask, db_connect,
                        heading, load_config, log, prompt, query, run, show_data_status)

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def newest_bhav_date():
    dates = []
    for folder in (NSE_DIR, BSE_DIR):
        for f in folder.glob("BhavCopy_*_CM_0_0_0_*_F_0000.*"):
            m = re.search(r"_(\d{8})_F_0000", f.name)
            if m:
                dates.append(dt.datetime.strptime(m.group(1), "%Y%m%d").date())
    return max(dates) if dates else None


def data_files(d):
    """[(label, path or None, expected name)] for the six files the site uploads."""
    ymd = d.strftime("%Y%m%d")
    wanted = [
        ("NSE bhav", [NSE_DIR / f"BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv"]),
        ("BSE bhav", [BSE_DIR / f"BhavCopy_BSE_CM_0_0_0_{ymd}_F_0000.CSV"]),
        ("MF NAV", [MF_DIR / f"{ymd}MutualFund.xlsx", MF_DIR / f"{ymd}MutualFund.txt"]),
        ("Screener", [SCREENER_DIR / f"{ymd}ScreenerDaily.csv"]),
        ("BSEMidCap", [INDEX_DIR / f"{ymd}_BSEMidCap.csv"]),
        ("BSESmallCap", [INDEX_DIR / f"{ymd}_BSESmallCap.csv"]),
    ]
    return [(label, next((p for p in paths if p.exists()), None), paths[0].name) for label, paths in wanted]


def mosl_files(d):
    """MOSL files for exactly this date, e.g. 20260909_TradeSummary.xlsx, 20260909_CashPositions_Model.xlsx."""
    ymd = d.strftime("%Y%m%d")
    return sorted(f for f in MOSL_DIR.glob(f"{ymd}_*.xlsx") if not f.name.startswith("~$"))


def main():
    cfg = load_config()
    conn = db_connect(cfg)

    heading("UPLOAD DAILY DATA - what is in the database now")
    show_data_status(conn)

    proposed = newest_bhav_date()
    log("")
    while True:
        ans = prompt(f"Upload data for {proposed}? Enter/y = yes, or type another date (yyyy-mm-dd), n = stop:")
        if ans.lower() in ("n", "no"):
            return
        if ans.lower() in ("", "y", "yes"):
            trade_date = proposed
            break
        try:
            trade_date = dt.date.fromisoformat(ans)
            break
        except ValueError:
            log(f"  '{ans}' is not y, n or a date like {proposed}")

    already = query(conn, "SELECT COUNT(1) FROM nse_price_history WHERE date = %s", (trade_date,))[0][0]
    if already:
        log(f"\nNOTE: NSE data for {trade_date} is already in the database ({already} rows).")

    heading(f"Files for {trade_date}")
    files = data_files(trade_date)
    missing = [label for label, path, _ in files if path is None]
    for label, path, name in files:
        log(f"  {label:<12} {path.name if path else 'MISSING  (' + name + ')'}")
    log(f"  {'NIFTY':<12} downloaded from NSE during the upload")
    mosl = mosl_files(trade_date)
    if mosl:
        log("  MOSL files:")
        for f in mosl:
            log(f"    {f.name}")
    else:
        log("  MOSL files:  none for this date")

    if missing:
        log(f"\nCannot upload: missing {', '.join(missing)}. Place the files and run again.")
        return
    if not ask(f"\nUpload all of the above for {trade_date}?"):
        return

    site = Site(cfg)
    log("\nUploading data files... (a few minutes)")
    log(f"  Site says: {site.post('/admin/oneclickuploadstatus', {'date': trade_date.isoformat()})}")
    for f in mosl:
        with open(f, "rb") as fh:
            msg = site.post("/admin/uploadmosltxnstatus", files={"file": (f.name, fh, XLSX)})
        log(f"  {f.name}: {msg}")

    heading("AFTER UPLOAD - what is in the database now")
    ok = show_data_status(conn, expected=trade_date)
    if mosl:
        n = query(conn, "SELECT COUNT(1) FROM mosl_transaction WHERE date = %s", (trade_date,))[0][0]
        log(f"{'MOSL txns':<12} {str(trade_date):<12} {n:>7}  (rows dated {trade_date}; trade summaries can "
            f"also hold earlier dates)")
    log("\nAll data is uploaded for " + str(trade_date) if ok
        else "\nSome data is NOT at " + str(trade_date) + " - see the lines marked above.")
    conn.close()


if __name__ == "__main__":
    run(main, "upload")
