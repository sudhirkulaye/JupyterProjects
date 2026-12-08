# EOD Process

Three double-click programs, run in order. The bats are in `C:\MyDocuments\03Business\03DailyData`. Each shows the database first and asks before changing anything,
and writes a log to `C:\temp\EODProcess\` (kept out of 03Business, which is copied between laptops).

| Bat | Does |
|---|---|
| `1_UploadDailyData.bat` | Shows latest date + row counts (and previous date) for NSE, BSE, MF NAV, Screener, 3 indices. Proposes the newest date in the NSE/BSE bhav folders (Enter = yes, or type a date). Lists that date's files, including MOSL files named `<yyyymmdd>_*.xlsx` (skipped if none). On yes uploads them all, then shows the dates and counts again with anything not at the date flagged. |
| `2_RunEODProcs.bat` | Shows the data status against the EOD date (latest NSE date). On yes runs the Workbench patches + `call ap_process_eod()`. Shows `log_table`; on success truncates it, on a MySQL error shows the error and keeps `log_table`. |
| `3_ProcessIndexData.bat` | Shows NIFTY / BSEMidCap / BSESmallCap dates against the EOD date. If any is behind, offers to re-download (NIFTY from NSE) / re-upload (BSE files) and re-check. When all are current, makes sure `ResultTracker.xlsx` is closed, then on yes computes index statistics + result tracker and checks `index_statistics.last_updated` and the ResultTracker file time. |

Program 2 talks only to MySQL. Programs 1 and 3 also need the site running on `http://localhost`:
they log in behind the scenes because the Java code does the file parsing and index maths.
Needs Python with `pymysql` and `requests`.

Also here: `move_eod_data.py`, run by `03DailyData\RunMoveEODData.bat` - copies EOD files out of the zips in
that folder into NseData, BseData, MutualFunds, ScreenerDaily, IndexData, MOSLTransactions (never overwrites).

## Settings

- Database: shared `..\DataBaseAccess\db_config.ini` (see `DataBaseAccess\README.md`).
- `eod_config.ini` (not in git): the site admin login only.

```ini
[site]
url = http://localhost
username = <admin login, or empty to be asked>
password = <admin password, or empty to be asked>
```
