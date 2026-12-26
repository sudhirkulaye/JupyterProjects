#!/usr/bin/env python3
"""cf_tools.py - append critical-factor (CF) rows to AnalystVeiwInsight.xlsx safely.

Edits the sheet XML directly, so formulas, styles, external links and every
untouched part of the workbook stay byte-identical. Never save this workbook
with openpyxl; it is used here only to read. Needs Python 3.9+ and openpyxl.

  suggest  WB --sheet ambit|mosl --rows rows.txt
  append   WB OUT --sheet ambit|mosl --rows rows.txt --tickers "A,B,C" [--allow-new]
  insertcv WB OUT --add "TICKER|Stock name|AFTER_TICKER" [--add ...]
  retag    WB OUT --sheet ambit|mosl --set 1037=BAJFINANCE [--set ...] [--allow-new]
  retext   WB OUT --sheet ambit|mosl --rows rows.txt
  audit    WB

rows.txt (UTF-8): one CF per line, "YYYY-MM-DD | Name | Category / Theme | Critical Factors".
"""
import argparse, collections, copy, datetime, difflib, html, re, sys, zipfile
import openpyxl

SHEETS = {'ambit': 'Ambit Emails', 'mosl': 'MOSL Emails'}
CV = 'ConsolidatedView'
ROW = re.compile(r'<row [^>]*?(?:/>|>.*?</row>)', re.S)
S = ' t="str"'
esc = lambda s: html.escape(s, quote=False)


# ---------- reading ----------
def parts(path):
    """Map sheet name -> XML part. Never hard-code sheet1.xml etc."""
    z = zipfile.ZipFile(path)
    wb = z.read('xl/workbook.xml').decode('utf-8')
    rel = {}
    for r in re.findall(r'<Relationship [^>]+>', z.read('xl/_rels/workbook.xml.rels').decode('utf-8')):
        rel[re.search(r' Id="([^"]+)"', r)[1]] = 'xl/' + re.search(r'Target="([^"]+)"', r)[1]
    return z, {html.unescape(re.search(r'name="([^"]+)"', s)[1]): rel[re.search(r'r:id="([^"]+)"', s)[1]]
               for s in re.findall(r'<sheet [^>]+>', wb)}


def load(path):
    """cv: ticker -> (row, name, mcap, cmp). emails: sheet -> [(row, ticker, date, name)]."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    cv = {}
    for i, r in enumerate(wb[CV].iter_rows(min_row=2, min_col=3, max_col=6, values_only=True), 2):
        if r[1]:
            cv[str(r[1]).strip()] = (i, str(r[0] or '').strip(), r[2], r[3])
    em = {}
    for s in SHEETS.values():
        em[s] = [(i, str(r[0] or '').strip(), r[1], str(r[2] or '').strip())
                 for i, r in enumerate(wb[s].iter_rows(min_row=2, max_col=3, values_only=True), 2)
                 if any(x is not None for x in r)]
    return cv, em


def read_rows(path):
    out = []
    for n, l in enumerate(open(path, encoding='utf-8-sig').read().splitlines(), 1):
        if not l.strip():
            continue
        f = [x.strip() for x in l.strip().split(' | ')]
        if len(f) != 4:
            sys.exit(f'Line {n}: {len(f)} fields, expected 4. A stray " | " inside the text? Fix the row first.')
        datetime.date.fromisoformat(f[0])
        out.append(f)
    return out or sys.exit('No rows found.')


def labels(em, sheet, cv):
    return collections.Counter(t for _, t, _, _ in em[sheet] if t and t not in cv)


# ---------- writing ----------
def save(src, out, changed, drop=()):
    """Copy every part as is, except the changed / dropped ones, then check the result."""
    zi = zipfile.ZipFile(src)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zo:
        for i in zi.infolist():
            if i.filename in drop:
                continue
            data = changed[i.filename].encode('utf-8') if i.filename in changed else zi.read(i)
            zo.writestr(copy.copy(i), data, zipfile.ZIP_DEFLATED)   # copy(): writestr mutates the ZipInfo
    a, b = zipfile.ZipFile(src), zipfile.ZipFile(out)
    assert b.testzip() is None
    import xml.dom.minidom as md
    for p in changed:
        md.parseString(b.read(p))
    diff = [n for n in b.namelist() if a.read(n) != b.read(n)]
    assert set(diff) <= set(changed), diff
    print('changed parts:', diff, '| dropped:', list(drop))


def fval(col, r, style, rng, v):
    """F (Mcap, text) or G (CMP, number) cell: lookup formula plus cached value."""
    k = {'F': 2, 'G': 3}[col]
    num = col == 'G' and v not in (None, '')
    return (f'<c r="{col}{r}" s="{style}"' + ('' if num else ' t="str"') +
            f'><f>IFERROR(VLOOKUP($A{r},{rng},{k},FALSE),"")</f><v>{"" if v is None else esc(str(v))}</v></c>')


def lookup_range(xml):
    ends = {int(x) for x in re.findall(r'ConsolidatedView!\$D\$1:\$F\$(\d+)', xml)}
    return f'ConsolidatedView!$D$1:$F${max(ends)}'


def check_ticker(t, cv, lab, allow_new):
    if t in cv or t in lab or allow_new:
        return
    near = difflib.get_close_matches(t, list(cv) + list(lab), 4, 0.6)
    sys.exit(f'"{t}" is neither a {CV} ticker nor an existing label on this sheet. Close: {near}. '
             'Use --allow-new only for a deliberate new label or stock.')


def cmd_append(a):
    sheet = SHEETS[a.sheet]
    rows, tick = read_rows(a.rows), [t.strip() for t in a.tickers.split(',')]
    if len(rows) != len(tick):
        sys.exit(f'{len(rows)} rows but {len(tick)} tickers')
    cv, em = load(a.wb)
    lab = labels(em, sheet, cv)
    seen = {(str(d)[:10], n) for _, _, d, n in em[sheet]}
    for f, t in zip(rows, tick):
        check_ticker(t, cv, lab, a.allow_new)
        if (f[0], f[1]) in seen:
            sys.exit(f'Already in {sheet}: {f[0]} {f[1]}')
    z, p = parts(a.wb)
    P = p[sheet]
    x = z.read(P).decode('utf-8')
    last_xml = ROW.findall(x)[-1]
    last = int(re.search(r'r="(\d+)"', last_xml)[1])
    if last != em[sheet][-1][0]:
        sys.exit(f'Last XML row {last} is not the last filled row {em[sheet][-1][0]}; look before appending.')
    st = {c: re.search(rf'<c [^>]*?r="{c}{last}"[^>]*? s="(\d+)"', last_xml) for c in 'ABCDEFG'}
    st = {c: m[1] if m else d for (c, m), d in zip(st.items(), ('1', '8', '2', '2', '2', '20', '18'))}
    rng, new = lookup_range(x), ''
    for n, (f, t) in enumerate(zip(rows, tick), last + 1):
        serial = (datetime.date.fromisoformat(f[0]) - datetime.date(1899, 12, 30)).days
        ht = min(409.5, 15 * (len(f[3]) // 125 + 2))                # 409.5 is Excel's maximum
        txt = lambda c, v: (f'<c r="{c}{n}" s="{st[c]}" t="inlineStr"><is>'
                            f'<t xml:space="preserve">{esc(v)}</t></is></c>')
        mc, cmp_ = cv[t][2:] if t in cv else (None, None)
        new += (f'<row r="{n}" spans="1:7" ht="{ht}" customHeight="1">' + txt('A', t) +
                f'<c r="B{n}" s="{st["B"]}"><v>{serial}</v></c>' + txt('C', f[1]) + txt('D', f[2]) + txt('E', f[3]) +
                fval('F', n, st['F'], rng, mc) + fval('G', n, st['G'], rng, cmp_) + '</row>')
    end = last + len(rows)
    x2 = x.replace('</sheetData>', new + '</sheetData>', 1)
    x2 = re.sub(r'<dimension ref="A1:G\d+"/>', f'<dimension ref="A1:G{end}"/>', x2, count=1)
    save(a.wb, a.out, {P: x2})
    # read back
    ws = openpyxl.load_workbook(a.out, read_only=True, data_only=True)[sheet]
    got = list(ws.iter_rows(min_row=last + 1, max_row=end, max_col=7, values_only=True))
    assert [list(r[2:5]) for r in got] == [f[1:] for f in rows] and [r[0] for r in got] == tick
    assert load(a.out)[1][sheet][:-len(rows)] == em[sheet]
    print(f'{sheet}: {len(rows)} rows added, {last + 1} to {end}')
    for n, r in enumerate(got, last + 1):
        flag = '  <-- INITIATION, not in ConsolidatedView' if 'initiated' in r[3].lower() and r[0] not in cv else ''
        print(f'  {n} | {r[0]} | {str(r[1])[:10]} | {r[2][:60]} | {r[5]} | {r[6]}{flag}')


def cmd_retag(a):
    sheet = SHEETS[a.sheet]
    cv, em = load(a.wb)
    lab, (z, p) = labels(em, sheet, cv), parts(a.wb)
    P = p[sheet]
    x = z.read(P).decode('utf-8')
    rng = lookup_range(x)
    for s in a.set:
        r, t = s.split('=', 1)
        check_ticker(t, cv, lab, a.allow_new)
        row = re.search(rf'<row r="{r}"[ >].*?</row>', x, re.S)[0]
        sty = lambda c: re.search(rf'<c [^>]*?r="{c}{r}"[^>]*? s="(\d+)"', row)[1]
        mc, cmp_ = cv[t][2:] if t in cv else (None, None)
        cell = {'A': f'<c r="A{r}" s="{sty("A")}" t="inlineStr"><is><t>{esc(t)}</t></is></c>',
                'F': fval('F', r, sty('F'), rng, mc), 'G': fval('G', r, sty('G'), rng, cmp_)}
        new = row
        for c, v in cell.items():
            new = re.sub(rf'<c [^>]*?r="{c}{r}"[^>]*?(?:/>|>.*?</c>)', lambda m: v, new, count=1, flags=re.S)
        x = x.replace(row, new, 1)
        print(sheet, r, '->', t, mc, cmp_)
    save(a.wb, a.out, {P: x})


def cmd_retext(a):
    """Correct rows already on the sheet: new Category / Theme (D) and Critical Factors (E), found by date and name."""
    sheet, rows = SHEETS[a.sheet], read_rows(a.rows)
    _, em = load(a.wb)
    z, p = parts(a.wb)
    P = p[sheet]
    x, done = z.read(P).decode('utf-8'), []
    for f in rows:
        hit = [r for r, _, d, n in em[sheet] if (str(d)[:10], n) == (f[0], f[1])]
        if len(hit) != 1 or hit[0] in done:
            sys.exit(f'{len(hit)} rows in {sheet} for {f[0]} {f[1]}, expected 1')
        r = hit[0]
        row = next(q for q in ROW.findall(x) if re.match(rf'<row [^>]*?r="{r}"', q))
        new = row
        for c, v in (('D', f[2]), ('E', f[3])):
            sty = re.search(rf'<c [^>]*?r="{c}{r}"[^>]*? s="(\d+)"', row)[1]
            cell = f'<c r="{c}{r}" s="{sty}" t="inlineStr"><is><t xml:space="preserve">{esc(v)}</t></is></c>'
            new, k = re.subn(rf'<c r="{c}{r}"[^>]*?(?:/>|>.*?</c>)', lambda m: cell, new, count=1, flags=re.S)
            assert k == 1, (r, c)
        x = x.replace(row, new, 1)
        done.append(r)
    save(a.wb, a.out, {P: x})
    ws = openpyxl.load_workbook(a.out, read_only=True, data_only=True)[sheet]
    got = {i: v for i, v in enumerate(ws.iter_rows(min_row=1, max_row=max(done), max_col=5, values_only=True), 1) if i in done}
    for r, f in zip(done, rows):
        assert list(got[r][2:5]) == f[1:], r
        print(f'  {sheet} {r} | {got[r][0]} | {f[1][:60]} | text replaced')


def valuation_cache(z):
    """Cached ResultTracker.xlsx 'Valuation' rows: ticker -> {column: (type, value)}."""
    for n in z.namelist():
        if re.fullmatch(r'xl/externalLinks/externalLink\d+\.xml', n):
            e = z.read(n).decode('utf-8')
            names = re.findall(r'<sheetName val="([^"]+)"', e)
            if 'Valuation' in names:
                block = re.search(rf'<sheetData sheetId="{names.index("Valuation")}"[^>]*>(.*?)</sheetData>', e, re.S)[1]
                out = {}
                for r in re.findall(r'<row [^>]*>(.*?)</row>', block, re.S):
                    d = {c: (t, v) for c, t, v in re.findall(r'<cell r="([A-Z]+)\d+"(?: t="(\w+)")?><v>(.*?)</v>', r)}
                    if 'B' in d:
                        out[html.unescape(d['B'][1])] = d
                return out
    return {}


def col(n):
    s = ''
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def cmd_insertcv(a):
    """Insert stock rows in ConsolidatedView. E-W formulas are copied from the row above; X-AA stay blank."""
    cv, _ = load(a.wb)
    z, p = parts(a.wb)
    val, P = valuation_cache(z), p[CV]
    x = z.read(P).decode('utf-8')
    i, j = x.index('<sheetData>') + 11, x.index('</sheetData>')
    head, body, tail = x[:i], x[i:j], x[j:]
    assert 't="array"' not in body and 't="shared"' not in body, 'array/shared formulas: this code does not shift them'
    assert not re.search(r'<(mergeCells|hyperlinks|dataValidations|legacyDrawing|drawing)', tail), 'extra ranges to shift'
    rows = {int(re.search(r'r="(\d+)"', r)[1]): r for r in ROW.findall(body)}
    assert ''.join(rows.values()) == body
    adds = []
    for s in a.add:
        t, name, after = [v.strip() for v in s.split('|')]
        if t in cv:
            sys.exit(f'{t} is already in {CV} row {cv[t][0]}')
        adds.append((cv[after][0], t, name))
    adds.sort(key=lambda q: q[0])
    if len({q[0] for q in adds}) != len(adds):
        sys.exit('Two stocks after the same row: insert them in two runs')
    mp = lambda r: r + sum(1 for q in adds if q[0] < r)             # old row -> new row

    def move(r, old, new):
        def f(m):
            bare = re.sub(r"\[\d+\][^!]*!\$[A-Z]+\$\d+(?::\$[A-Z]+\$\d+)?", '', m[2])
            refs = re.findall(r'(?<![A-Za-z0-9_])\$?[A-Z]{1,3}\$?(\d+)(?![\d(])', bare)
            assert all(int(k) == old for k in refs), (old, m[2])
            return f'<f{m[1]}>' + re.sub(rf'(?<![!:$A-Za-z0-9_])(\$?[A-Z]{{1,3}}){old}(?!\d)', rf'\g<1>{new}', m[2]) + '</f>'
        r = re.sub(rf'^<row r="{old}"', f'<row r="{new}"', r)
        r = re.sub(rf'(<c [^>]*?r="[A-Z]+){old}"', rf'\g<1>{new}"', r)
        return re.sub(r'<f([^>]*)>(.*?)</f>', f, r, flags=re.S)

    out, info = {mp(o): move(r, o, mp(o)) for o, r in rows.items()}, {}
    for old, t, name in adds:
        nr, src = mp(old) + 1, move(rows[old], old, mp(old) + 1)
        d, cells = val.get(t, {}), []
        for m in re.finditer(r'<c ([^>]*?)(?:/>|>(.*?)</c>)', src, re.S):
            c = re.search(r'r="([A-Z]+)', m[1])[1]
            sm = re.search(r' s="\d+"', ' ' + m[1])
            h = f'<c r="{c}{nr}"{sm[0] if sm else ""}'
            f = re.search(r'<f[^>]*>.*?</f>', m[2] or '', re.S)
            if c in 'CD':
                cells.append(f'{h} t="inlineStr"><is><t>{esc(name if c == "C" else t)}</t></is></c>')
            elif not f:
                cells.append(h + '/>')                              # never carry over another stock's text
            else:
                ty, v = d.get(col(1 + int(re.search(r',(\d+),FALSE', f[0])[1])), ('str', ''))
                if c == 'E' and v:
                    ty, v = 'str', f'{round(float(v) / 1000):,}K Cr'
                    v = 'K Cr' if v == '0K Cr' else v
                elif c == 'F' and v:
                    v = str(round(float(v)))
                if c in 'EF':
                    info.setdefault(t, {})[c] = v
                cells.append(f'{h}{S if ty == "str" else ""}>{f[0]}<v>{v}</v></c>')
        opening = re.match(r'<row [^>]*>', src)[0]
        out[nr] = opening + ''.join(cells) + '</row>'
        print(f'{t} -> {CV} row {nr};',
              'Mcap/CMP', info.get(t), '' if d else '(not in the ResultTracker cache: values blank until Excel recalculates)')
    head = re.sub(r'(<dimension ref="A1:[A-Z]+)\d+"', rf'\g<1>{max(out)}"', head)
    sh = lambda q: re.sub(r'([A-Z]+)(\d+)', lambda m: m[1] + str(mp(int(m[2]))), q)
    tail = re.sub(r'(<autoFilter ref=")([^"]+)', lambda m: m[1] + sh(m[2]), tail)
    tail = re.sub(r'(sqref=")([^"]+)', lambda m: m[1] + sh(m[2]), tail)
    prio = max(map(int, re.findall(r'priority="(\d+)"', tail)))
    rule = re.search(r'<cfRule type="colorScale".*?</cfRule>', tail, re.S)[0]
    cf = ''
    for old, t, _ in adds:
        prio += 1
        r = mp(old) + 1
        cf += (f'<conditionalFormatting sqref="G{r}:T{r}">' + re.sub(r'priority="\d+"', f'priority="{prio}"', rule) +
               '</conditionalFormatting>')
    k = tail.index('<conditionalFormatting')
    ch = {P: head + ''.join(out[k2] for k2 in sorted(out)) + tail[:k] + cf + tail[k:]}
    # workbook-level names; calcChain is dropped and Excel rebuilds it
    w = z.read('xl/workbook.xml').decode('utf-8')
    w = re.sub(r'(ConsolidatedView!\$A\$1:\$[A-Z]+\$)(\d+)', lambda m: m[1] + str(mp(int(m[2]))), w)
    if 'fullCalcOnLoad' not in w:
        w = re.sub(r'<calcPr ', '<calcPr fullCalcOnLoad="1" ', w)
    ch['xl/workbook.xml'] = w
    drop = [n for n in z.namelist() if n == 'xl/calcChain.xml']
    if drop:
        for n, pat in (('xl/_rels/workbook.xml.rels', r'<Relationship [^>]*calcChain[^>]*/>'),
                       ('[Content_Types].xml', r'<Override [^>]*calcChain[^>]*/>')):
            ch[n] = re.sub(pat, '', z.read(n).decode('utf-8'))
    # Emails sheets: longer lookup range, and cached Mcap/CMP for rows of the new stocks
    _, em = load(a.wb)
    for s in SHEETS.values():
        e = z.read(p[s]).decode('utf-8')
        e = re.sub(r'(ConsolidatedView!\$D\$1:\$F\$)(\d+)', lambda m: m[1] + str(int(m[2]) + len(adds)), e)
        rng = lookup_range(e)
        for r, t, _, _ in em[s]:
            if t in info:
                row = re.search(rf'<row r="{r}"[ >].*?</row>', e, re.S)[0]
                new = row
                for c, v in (('F', info[t].get('E')), ('G', info[t].get('F'))):
                    sty = re.search(rf'<c [^>]*?r="{c}{r}"[^>]*? s="(\d+)"', row)[1]
                    new = re.sub(rf'<c [^>]*?r="{c}{r}"[^>]*?>.*?</c>', lambda m: fval(c, r, sty, rng, v), new, count=1, flags=re.S)
                e = e.replace(row, new, 1)
        ch[p[s]] = e
    save(a.wb, a.out, ch, drop)
    new_cv, _ = load(a.out)
    for t, (r, n, m, c) in cv.items():
        assert new_cv[t] == (mp(r), n, m, c), t
    print('all', len(cv), 'existing stocks kept;', CV, 'now has', len(new_cv))


def cmd_suggest(a):
    sheet = SHEETS[a.sheet]
    cv, em = load(a.wb)
    lab = labels(em, sheet, cv)
    code = lambda n: (re.search(r'\(([A-Z0-9&\-]{2,12})\)\s*$', n) or [None, None])[1]
    hist = [(t, n) for s in SHEETS.values() for _, t, _, n in em[s]]
    for f in read_rows(a.rows):
        c, name = code(f[1]), re.sub(r'\s*\(.*', '', f[1]).lower()
        used = collections.Counter(t for t, n in hist if c and code(n) == c and t in cv)
        by_name = [t for t, v in cv.items() if difflib.SequenceMatcher(None, v[1].lower(), name).ratio() > 0.8]
        past = collections.Counter(t for _, t, _, n in em[sheet]
                                   if difflib.SequenceMatcher(None, re.sub(r'\s*\(.*', '', n).lower(), name).ratio() > 0.8)
        print(f'{f[1][:70]}\n    in CV: {c in cv} | same broker code: {dict(used)} | name match: {by_name} | past labels: {dict(past.most_common(4))}')
    print('labels in use on this sheet:', ', '.join(f'{k}({v})' for k, v in sorted(lab.items(), key=lambda q: q[0].lower())))


def cmd_audit(a):
    cv, em = load(a.wb)
    print(len(cv), 'stocks in', CV)
    for s in SHEETS.values():
        lab = labels(em, s, cv)
        print(f'{s}: last filled row {em[s][-1][0]}, dated {str(em[s][-1][2])[:10]}')
        print('  not in ConsolidatedView:', ', '.join(f'{k}({v})' for k, v in sorted(lab.items(), key=lambda q: q[0].lower())))
        blank = [r for r, t, _, _ in em[s] if not t]
        print('  blank tickers:', blank)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    for name in ('suggest', 'append', 'insertcv', 'retag', 'retext', 'audit'):
        q = sp.add_parser(name)
        q.add_argument('wb')
        if name in ('append', 'insertcv', 'retag', 'retext'):
            q.add_argument('out')
        if name in ('suggest', 'append', 'retag', 'retext'):
            q.add_argument('--sheet', choices=SHEETS, required=True)
        if name in ('suggest', 'append', 'retext'):
            q.add_argument('--rows', required=True)
        if name == 'append':
            q.add_argument('--tickers', required=True)
        if name in ('append', 'retag'):
            q.add_argument('--allow-new', action='store_true')
        if name == 'insertcv':
            q.add_argument('--add', action='append', required=True)
        if name == 'retag':
            q.add_argument('--set', action='append', required=True)
    a = ap.parse_args()
    if getattr(a, 'out', None) == a.wb:
        sys.exit('OUT must differ from WB: keep the original as the backup')
    globals()['cmd_' + a.cmd](a)
