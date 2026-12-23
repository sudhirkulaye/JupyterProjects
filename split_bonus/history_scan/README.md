# history_scan: one-off cleanup of old nse_price_history closes (2026-12-23)

Run in order from a work folder outside the repo (the .pkl files land there); every step only reads MySQL.

1. `python scan.py nse.pkl` - dump nse_price_history
2. `python ev.py` - every NSE bonus/split (cache `BonusSplitIPO\nse_corporate_actions.csv`, now back to 2015): adjusted or not, from the stored close jump on the ex-date
3. `python cls.py` - every one-day close move beyond -32% / +45%: spike, NSE event, demerger/other, data gap, unexplained
4. `python rowfix.py` - rows whose close / next day's NSE previous close disagrees with the cumulative bonus/split factor, in short runs with good rows on both sides
5. `python gen.py` then `python write.py` - `BonusSplitIPO\scripts\<stamp>_price_history_cleanup.sql` + `_report.md`
6. `python test.py <sql>` - runs the script 3 times on zz_test_ copies and drops them

Gates (safe to run twice): a row changes only while close = the old wrong value; an event only while the
ex-date close still jumps by the ratio (@a = jump / ratio near 1).
7. `python demerge.py` - demergers (factor = ex-date open / previous close) + TOUCHWOOD 1.5:1 bonus -> `<stamp>_demerger_adjust.sql`; test with `python test_single_check.py <sql>`
