"""safe_update.py: the one command for every change to AnalystVeiwInsight.xlsx.

  python safe_update.py [--append ambit|mosl ROWS TICKERS] [--insertcv "TICKER|Name|AFTER"] [--retag ambit|mosl ROW=TICKER]
                        [--retext ambit|mosl ROWS] [--edits edits.json] [--recolour opposite|all] [--reco] [--job NAME] [--wb PATH] [--apply]

Without --apply it is a trial: everything runs on a copy and the workbook is not touched. With --apply it
  1. stops if Excel has the workbook open
  2. makes the changes on a working copy, in the order above, and checks each step by its own rules
  3. on the first update of the day, makes a dated backup in ExcelBackup and confirms it is identical; later updates that day
     keep that one (Sudhir, 24-Dec-2026: one backup a day is enough). --backup makes an extra one
  4. replaces the workbook only if it has not changed since step 1, then checks the saved file

ROWS    a text file with one CF per line, or the day's .md file (the ```text block under "## Critical Factors" is used)
TICKERS "Banks,EMS,POLYMED", one per row, chosen by Claude. Give "?" to see the program's suggestions; nothing is changed then.
"""
import argparse, datetime, hashlib, json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path
import aview, cf_tools

HERE = Path(__file__).resolve().parent
STOCK_DIR = Path(r'C:\MyDocuments\03Business\05ResearchAndAnalysis\StockInvestments')
WB = STOCK_DIR / 'CoworkProject' / 'ResearchIntelligence' / 'AnalystVeiwInsight.xlsx'
TRACKER = STOCK_DIR / 'QuarterResultsScreenerExcels' / 'DBInsert' / 'AnalystViewTracker.xlsx'       # read only
EMAIL = {'ambit': 'Ambit Emails', 'mosl': 'MOSL Emails'}


class Stop(Exception): pass


def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mark(p):
    s = os.stat(p); return s.st_mtime_ns, s.st_size, digest(p)


def must_be_closed(p):
    """Excel denies write access to a workbook it has open. The ~$ file is not used: an old one can be left behind."""
    try:
        with open(p, 'r+b'): pass
    except PermissionError: raise Stop(f'{Path(p).name} is open in Excel (or locked). Close it and run again. Nothing was changed.')


def todays_backup(wb):
    """the first readable backup made today, or None"""
    for p in sorted((wb.parent / 'ExcelBackup').glob(f'{wb.stem}_Old{datetime.date.today():%Y%m%d}*.xlsx'), key=lambda p: p.stat().st_mtime):
        try: aview.Book(p); return p
        except Exception: continue


def backup(wb, job):
    d = wb.parent / 'ExcelBackup'; d.mkdir(exist_ok=True)
    base = f'{wb.stem}_Old{datetime.date.today():%Y%m%d}' + (f'_{job}' if job else '')
    for x in [''] + [f'_{c}' for c in 'bcdefghijklmnopqrstuvwxyz']:
        p = d / f'{base}{x}.xlsx'
        try:
            with open(p, 'xb') as o: o.write(wb.read_bytes())             # 'x': never overwrites
            return p
        except FileExistsError: continue
    raise Stop('no free backup name for today. Nothing was replaced.')


def rows_file(path, tmp, n):
    t = Path(path).read_text(encoding='utf-8-sig')
    if str(path).lower().endswith('.md'):
        m = re.search(r'^## Critical Factors\s*\n+```text\n(.*?)\n```', t, re.S | re.M)
        if not m: raise Stop(f'no ```text block under "## Critical Factors" in {path}')
        t = m.group(1)
    p = tmp / f'rows{n}.txt'; p.write_text(t + '\n', encoding='utf-8'); return p


def tool(*a):
    r = subprocess.run([sys.executable, str(HERE / a[0]), *map(str, a[1:])], capture_output=True, encoding='utf-8',
                       env={**os.environ, 'PYTHONUTF8': '1'})
    print((r.stdout or '').rstrip())
    if r.returncode: raise Stop(f'{a[0]}: ' + ((r.stderr or '').strip().splitlines() or ['a check failed, see above'])[-1] + ' Nothing was changed.')


def check_emails(before, after, added, retagged, retexted={}):
    """old email rows unchanged, new ones only at the bottom, other sheets as they were. retexted: {(sheet, date, name): (D, E)}"""
    a, b, tags = aview.Book(before), aview.Book(after), set(retagged)
    rows = lambda book, sheet: [(n, [r.get(c) for c in 'ABCDE']) for n, r in book.rows(sheet)]
    for k, s in EMAIL.items():
        x, y = rows(a, s), rows(b, s)
        if len(y) != len(x) + added.get(k, 0): raise Stop(f'{s}: {len(y) - len(x)} rows added, expected {added.get(k, 0)}')
        for (n, p), (m, q) in zip(x, y):
            want = retexted.get((k, str(p[1]), p[2]))
            if n != m or p[1:3] != q[1:3] or q[3:] != (list(want) if want else p[3:]) or (p[0] != q[0] and (k, n) not in tags): raise Stop(f'{s} row {n} changed')
    for s in ('Economy', 'Sector'):
        if a.xml[s] != b.xml[s]: raise Stop(f'{s} changed')
    views = lambda book: {r['D'].strip(): [r.get(c) for c in ('C', 'X', 'Y', 'Z', 'AA')] for n, r in book.rows('ConsolidatedView') if n > 8 and r.get('D')}
    x, y = views(a), views(b)
    if any(y.get(t) != v for t, v in x.items()): raise Stop('an existing ConsolidatedView stock changed')
    print(f'check: {"all other" if retexted else "old"} email rows and stock views unchanged; {len(y) - len(x)} stock(s) added to ConsolidatedView')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--append', nargs=3, action='append', default=[], metavar=('SHEET', 'ROWS', 'TICKERS'))
    ap.add_argument('--insertcv', action='append', default=[])
    ap.add_argument('--retag', nargs=2, action='append', default=[], metavar=('SHEET', 'ROW=TICKER'))
    ap.add_argument('--retext', nargs=2, action='append', default=[], metavar=('SHEET', 'ROWS'), help='correct the text of rows already there')
    ap.add_argument('--allow-new', action='store_true', help='a deliberate new label or stock in --append / --retag')
    ap.add_argument('--edits'); ap.add_argument('--recolour', choices=('opposite', 'all')); ap.add_argument('--reco', action='store_true')
    ap.add_argument('--tracker', default=str(TRACKER)); ap.add_argument('--job', default=''); ap.add_argument('--wb', default=str(WB))
    ap.add_argument('--backup', action='store_true', help='make a new backup even if there is one from today')
    ap.add_argument('--apply', action='store_true'); ap.add_argument('--keep', help='also save the resulting copy here')
    a = ap.parse_args(); wb = Path(a.wb).resolve()
    if not (a.append or a.insertcv or a.retag or a.retext or a.edits or a.recolour or a.reco): ap.error('nothing to do')
    if any(s not in EMAIL for s, *_ in a.append + a.retag + a.retext): ap.error('the sheet must be ambit or mosl')
    if a.job and not re.fullmatch(r'\w+', a.job): ap.error('--job: letters, digits and _ only')
    if a.keep and Path(a.keep).exists(): ap.error('--keep: that file already exists')
    if a.insertcv and a.edits:
        fixed = [k for k in json.loads(Path(a.edits).read_text(encoding='utf-8')).get('cells', {}).get('ConsolidatedView', {}) if re.fullmatch(r'(X|Y|AA)\d+', k)]
        if fixed: raise Stop(f'--insertcv moves the rows, so name these cells by ticker (X:AUBANK), not by row: {fixed[:5]}. Nothing was changed.')
    if a.apply: must_be_closed(wb)
    start = mark(wb); new = ['--allow-new'] if a.allow_new else []
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t); cur = tmp / 'step0.xlsx'; shutil.copyfile(wb, cur); n = 0
        if digest(cur) != start[2]: raise Stop('the workbook changed while it was being copied. Run again.')

        def step(name, *before, mid=(), tail=()):
            nonlocal cur, n
            n += 1; out = tmp / f'step{n}.xlsx'; tool(name, *before, cur, *mid, out, *tail); cur = out

        # 1. email sheets and new stocks
        ready = [(s, rows_file(r, tmp, i), k) for i, (s, r, k) in enumerate(a.append)]
        if any('?' in k or not k.strip() for _, _, k in ready):
            for s, r, k in ready: tool('cf_tools.py', 'suggest', cur, '--sheet', s, '--rows', r)
            print('\nSuggestions only. Choose one ticker per row and run again. Nothing was changed.'); return 2
        first, added = cur, {}
        for s, r, k in ready:
            step('cf_tools.py', 'append', tail=('--sheet', s, '--rows', r, '--tickers', k, *new))
            added[s] = added.get(s, 0) + len(cf_tools.read_rows(r))
        if a.insertcv: step('cf_tools.py', 'insertcv', tail=[x for v in a.insertcv for x in ('--add', v)])
        for s, v in a.retag: step('cf_tools.py', 'retag', tail=('--sheet', s, '--set', v, *new))
        texts = {}
        for i, (s, r) in enumerate(a.retext):
            f = rows_file(r, tmp, f'_text{i}'); step('cf_tools.py', 'retext', tail=('--sheet', s, '--rows', f))
            for d, name, theme, cf in cf_tools.read_rows(f):
                texts[(s, str((datetime.date.fromisoformat(d) - datetime.date(1899, 12, 30)).days), name)] = (theme, cf)
        if cur != first: check_emails(first, cur, added, [(s, int(v.split('=')[0])) for s, v in a.retag], texts)

        # 2. ConsolidatedView, Economy, Sector
        second = cur
        if a.edits: step('aview.py', 'apply', mid=(Path(a.edits).resolve(),))
        if a.recolour: step('aview.py', 'recolour', tail=['--all'] if a.recolour == 'all' else [])
        if a.reco: step('refresh_reco.py', mid=(a.tracker,))
        if cur != second: tool('aview.py', 'check', second, cur)
        if a.keep: shutil.copyfile(cur, a.keep)
        if not a.apply: print('\nTRIAL OK. The workbook was not touched. Add --apply to do it for real.'); return 0

        # 3. backup, then replace
        must_be_closed(wb)
        if mark(wb) != start: raise Stop('the workbook changed after this run started (saved by you or another session). Nothing was replaced. Run again.')
        b = None if a.backup else todays_backup(wb); made = b is None
        if made: b = backup(wb, a.job)
        if made and digest(b) != start[2]: raise Stop(f'the backup {b.name} is not identical to the workbook. Nothing was replaced.')
        want = digest(cur); (wb.parent / 'ExcelBackup').mkdir(exist_ok=True); staged = wb.parent / 'ExcelBackup' / f'~staged_{os.getpid()}.tmp'       # same drive, so the swap is one step
        try:
            shutil.copyfile(cur, staged)
            if digest(staged) != want: raise Stop('the staged file is damaged. Nothing was replaced.')
            must_be_closed(wb)
            if mark(wb) != start: raise Stop(f'the workbook changed while the backup was made. Nothing was replaced. Backup: {b.name}')
            try: os.replace(staged, wb)
            except PermissionError: raise Stop(f'the workbook was opened just now. Nothing was replaced. Backup: {b.name}')
        finally: staged.unlink(missing_ok=True)
        if digest(wb) != want: raise Stop(f'the saved file is not the one that was checked. Restore it from {b}')
        aview.Book(wb); print(f'\nDONE. Backup: {b.name} ({"new" if made else "from earlier today"}). The saved file was checked.'); return 0


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8'); sys.stderr.reconfigure(encoding='utf-8')
    try: sys.exit(main())
    except Stop as e: print('\nSTOPPED:', e); sys.exit(1)
