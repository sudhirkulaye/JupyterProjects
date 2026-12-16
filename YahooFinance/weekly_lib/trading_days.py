"""NSE/BSE trading days, from the same holiday list the daily-data download uses
(JupyterProjects\\EODProcess\\NseBseHolidays.txt, checked there by CheckTradingDay.ps1).

The list holds one date per line (yyyy-MM-dd, then a comment). Refresh it when NSE publishes next year's calendar.
"""
from datetime import date, timedelta
from pathlib import Path

HOLIDAYS_FILE = Path(__file__).resolve().parents[2] / "EODProcess" / "NseBseHolidays.txt"


def load_holidays(path=HOLIDAYS_FILE):
    """{date: name} of NSE/BSE holidays. Empty if the file is missing."""
    holidays = {}
    if not Path(path).exists():
        return holidays
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if len(text) >= 10 and text[:4].isdigit() and text[4] == "-":
            try:
                holidays[date.fromisoformat(text[:10])] = text[10:].strip() or "holiday"
            except ValueError:
                pass
    return holidays


def last_trading_day(on=None, log=print, path=HOLIDAYS_FILE):
    """The latest NSE/BSE trading day on or before `on` (default today): weekends and listed holidays are skipped.
    When the holiday list has no dates for a year, only weekends are skipped for that year and a warning is logged."""
    d = on or date.today()
    holidays = load_holidays(path)
    years = {h.year for h in holidays}
    warned = set()
    while True:
        if d.weekday() >= 5:
            d -= timedelta(days=1)
            continue
        if d in holidays:
            log(f"  {d:%a %d-%b-%Y} was an NSE/BSE holiday ({holidays[d]}), going back a day")
            d -= timedelta(days=1)
            continue
        if d.year not in years and d.year not in warned:
            warned.add(d.year)
            log(f"  WARNING: {path.name if hasattr(path, 'name') else path} has no {d.year} holidays "
                f"(file: {path}); only weekends were skipped. Refresh it from NSE.")
        return d
