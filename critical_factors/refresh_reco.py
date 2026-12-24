"""Rebuild the broker reco lines (ConsolidatedView Z = Ambit, AA = MOSL) as plain text from AnalystViewTracker.xlsx.
usage: python refresh_reco.py <workbook in> <AnalystViewTracker.xlsx> <workbook out>
Rule (Sudhir, 23-Dec-2026): show the bottom-most tracker row for ticker + broker. exceptions.json holds the few rows that are plainly
wrong or missing, checked against the PDF or note; an entry is used only while the tracker's bottom row still shows the rating and
target in "when" (null = no row), so a corrected or new row wins by itself. Growth is calculated here (Y0 to Y2, 2 years), because the
tracker's own g% cells are formulas and can be empty when read from outside Excel. Revenue is in Rs crore."""
import re, sys, os, json, math, zipfile, html, pickle, datetime as dt, openpyxl
HERE = os.path.dirname(os.path.abspath(__file__)); src, trk, dst = sys.argv[1:4]
exc = json.load(open(os.path.join(HERE, 'exceptions.json'), encoding='utf-8'))
last, nrow, maxd = {}, 1, None
for i, r in enumerate(openpyxl.load_workbook(trk, read_only=True, data_only=True)['AnalystsReco'].iter_rows(min_row=2, max_col=53, values_only=True), 2):
    if not r[0]: continue
    nrow = i; maxd = max(maxd or r[2], r[2])
    k = (str(r[0]).strip(), r[6])
    if r[6] in ('AMBIT', 'MOSL'): last[k] = r
def ind(x):
    n = '-' if x < 0 else ''; x = abs(x)
    if 0 < x < 10: return n + ('%.1f' % x)
    s = str(int(math.floor(x + .5))); h, t = s[:-3], s[-3:]
    return n + (re.sub(r'(?<=\d)(?=(\d\d)+$)', ',', h) + ',' + t if h else t)
def g(a, b):
    return 'n.m.' if a <= 0 or b <= 0 else '%.1f%%' % (((b / a) ** .5 - 1) * 100)
num = lambda v: '%g' % v
day = lambda d: d.strftime('%d-%b-%y').lstrip('0')
used = []
def line(t, b):
    r, X = last.get((t, b)), exc.get(t + '|' + b); lab = 'Ambit' if b == 'AMBIT' else 'MOSL'
    if X and X['when'] == ([r[7], r[8]] if r else None): used.append(t + '|' + b); return X['line']
    if not r: return None
    out = ['%s Reco: %s / %s (%s)' % (lab, r[7], num(r[8]), day(r[2]))]; mult = str(r[46] or '').strip()
    if mult and not re.fullmatch(r'(?i)not available|n\.?/?a\.?|-', mult): out.append(mult)
    if r[10] is not None and r[12] is not None: out.append('Rev ₹%s Cr → ₹%s Cr (2yr CAGR %s)' % (ind(r[10]), ind(r[12]), g(r[10], r[12])))
    if r[42] is not None and r[44] is not None: out.append('EPS ₹%s → ₹%s (2yr CAGR %s)' % (ind(r[42]), ind(r[44]), g(r[42], r[44])))
    return '\n'.join(out)
z = zipfile.ZipFile(src); T = lambda n: z.read(n).decode('utf-8')
rid = re.search(r'<sheet name="ConsolidatedView"[^>]*r:id="([^"]+)"', T('xl/workbook.xml')).group(1)
path = 'xl/' + re.search(r'<Relationship [^>]*Id="%s"[^>]*Target="([^"]+)"|<Relationship [^>]*Target="([^"]+)"[^>]*Id="%s"' % (rid, rid), T('xl/_rels/workbook.xml.rels')).group(1)
ss = re.findall(r'<si>(.*?)</si>', T('xl/sharedStrings.xml'), re.S); s = T(path)
tx = lambda x: html.unescape(''.join(re.findall(r'<t[^>]*>(.*?)</t>', x, re.S)))
def val(a, body): return None if not body else tx(ss[int(re.search(r'<v>(\d+)</v>', body).group(1))]) if 't="s"' in a else tx(body) if 't="inlineStr"' in a else (re.search(r'<v>([^<]+)</v>', body) or [None, None])[1]  # numeric tickers (544467, 544937)
C = {m.group(1): (m.group(2), val(m.group(2), m.group(3))) for m in re.finditer(r'<c r="((?:D|Z|AA)\d+)"((?: [^>/]*)?)(?:/>|>(.*?)</c>)', s, re.S)}
assert '<f' not in ''.join(re.findall(r'<c r="(?:Z|AA)\d+"[^>/]*>(?:(?!</c>).)*</c>', s, re.S)), 'formulas in Z/AA: run freeze_reco.py first'
sty = lambda a: ' s="2"' if a is None else (re.search(r' s="\d+"', a) or [''])[0]
esc = lambda t: t.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
new = {}
for ref, (a, v) in C.items():
    if ref[0] == 'D' and v and int(ref[1:]) > 8:
        for c, b in (('Z', 'AMBIT'), ('AA', 'MOSL')):
            t = line(v.strip(), b); o = C.get(c + ref[1:], ('', None))[1]
            if t != (o and o.replace('\r\n', '\n')): new[c + ref[1:]] = (v.strip(), o, t)
note = re.sub(r'; the broker reco lines below in columns Z and AA.*?after adding records', '', C['Z4'][1]) + '; the broker reco lines below in columns Z and AA are plain text built from AnalystViewTracker.xlsx (AnalystsReco sheet) through row %d, dated %s, using the bottom-most row for each ticker and broker; rupee amounts there and in the text of columns X and Y are in ₹ crore (₹1K Cr = ₹1,000 crore); ask Claude to refresh them after adding records' % (nrow, day(maxd))
if note != C['Z4'][1]: new['Z4'] = ('note', C['Z4'][1], note)
for ref, (k, o, t) in new.items():
    a = C.get(ref, (None, None))[0]
    cell = '<c r="%s"%s/>' % (ref, sty(a)) if t is None else '<c r="%s"%s t="inlineStr"><is><t xml:space="preserve">%s</t></is></c>' % (ref, sty(a), esc(t))
    s, n = re.subn(r'<c r="%s"(?: [^>/]*)?(?:/>|>.*?</c>)' % ref, lambda m: cell, s, count=1, flags=re.S)
    if not n:  # cell missing: Z goes before AA, AA goes last in the row
        r = re.sub(r'\D', '', ref); m = re.search(r'<row r="%s"[^>]*>.*?</row>' % r, s, re.S); x = m.group(0); aa = '<c r="AA%s"' % r
        x = x.replace(aa, cell + aa, 1) if ref[0] == 'Z' and aa in x else x[:-6] + cell + '</row>'
        s = s[:m.start()] + x + s[m.end():]
with zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED) as w:
    for i in z.infolist(): w.writestr(i, s.encode('utf-8') if i.filename == path else z.read(i.filename))
pickle.dump(new, open(dst + '.reco.pkl', 'wb'))
print('tracker rows to', nrow, 'latest', maxd.date(), '| cells changed', len(new), '| exceptions used', used, '| not needed any more', [k for k in exc if k not in used])
