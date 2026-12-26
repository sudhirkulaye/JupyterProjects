"""aview.py: read, edit and check AnalystVeiwInsight.xlsx without disturbing anything else in the file.

  python aview.py pending <wb> [--ambit N] [--mosl N]     email rows after the last processed ones, as JSON
  python aview.py show    <wb> <Sheet> <first> <last>     rows of a sheet as JSON (ConsolidatedView: A-D and X-AA only)
  python aview.py apply   <wb in> <edits.json> <wb out>   write the edits to a NEW file
  python aview.py check   <wb before> <wb after>          layout and wording checks; exit code 1 if a check fails
  python aview.py recolour <wb in> <wb out> [--all]       fix the colour of old X/Y cells. Default: only green cells with a negative
                                                          stance and red cells with a positive one. --all: every cell off the rule

Colour rule for columns X and Y (Sudhir, 24-Dec-2026): positive or leaning positive = green; negative or leaning negative = red;
plain Neutral or Mixed = black. "apply" sets it from the opening words, then colours the parts: "However" part in the opposite colour
(red in a green or black story), the key debate red and bold, the rest in the story's colour. In an X or Y edit **phrase** becomes bold;
[[...]] forces red and {{...}} green for a sentence; {neg-first} at the very start is for a neutral story that opens with the negatives.

Economy and Sector cells take the same marks: **bold**, [[red]], {{green}}; the rest stays in the cell's own colour. A sector story has no
stance in its opening words, so it starts with {story:green}, {story:red}, {story:black} or {story:neg-first}, which applies the rule above.
{like:F14} at the very start copies the format of that cell first, for example when a trend word changes from Weakening to Mixed.

Coloured text is written to xl/sharedStrings.xml, as Excel does. The website's reader (POI 3.15) splits a multi-colour cell stored inside the
sheet (inlineStr) into several cells and shifts the columns, so never store rich text that way.

edits.json:
  {"cells":  {"ConsolidatedView": {"X10": "text", "Z1": "text"}, "Sector": {"C13": "text"}},
   "delete": {"Economy": [229, 230]},
   "insert": {"Economy": [{"after": 339, "like": 340, "values": {"B": "24-Dec-26", "C": "...", "D": "UPDATED", "G": "Ambit r1540"}}]}}
In ConsolidatedView use "X:AUBANK" or "Y:METALS - STEEL" (ticker or sub-industry title) instead of a row number: rows move.
Row numbers always mean the rows of the INPUT file. "like" is the row whose styles are copied. insert and delete work only on
Economy and Sector (no formulas there). Several inserts after the same row keep the order given.

Only the sheet XML is edited, so formulas, links, styles and other sheets stay byte for byte. Needs openpyxl for "check" only.
"""
import html, json, math, re, sys, zipfile

SHEETS = ['Ambit Emails', 'MOSL Emails', 'Economy', 'Sector', 'ConsolidatedView']
EDITABLE = {'Economy': None, 'Sector': None, 'ConsolidatedView': ('X', 'Y', 'Z', 'AA')}
WIDTH = {'B': 26, 'C': 90, 'D': 16, 'E': 16, 'F': 14, 'G': 22}          # characters per line, for row heights
esc = lambda t: t.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
colnum = lambda c: sum((ord(x) - 64) * 26 ** i for i, x in enumerate(reversed(c)))
CELL = re.compile(r'<c r="([A-Z]+)(\d+)"([^>]*?)(?:/>|>(.*?)</c>)', re.S)
ROW = re.compile(r'<row r="(\d+)"([^>]*?)(?:/>|>(.*?)</row>)', re.S)


class Book:
    def __init__(self, path):
        self.z = zipfile.ZipFile(path)
        T = lambda n: self.z.read(n).decode('utf-8')
        self.wb, rel = T('xl/workbook.xml'), T('xl/_rels/workbook.xml.rels')
        target = {}
        for tag in re.findall(r'<Relationship [^>]*>', rel):
            target[re.search(r'\bId="([^"]+)"', tag).group(1)] = re.search(r'Target="([^"]+)"', tag).group(1)
        self.path = {}
        for tag in re.findall(r'<sheet [^>]*>', self.wb):
            t = target[re.search(r'r:id="([^"]+)"', tag).group(1)]
            self.path[html.unescape(re.search(r'name="([^"]+)"', tag).group(1))] = t[1:] if t[0] == '/' else 'xl/' + t
        assert list(self.path) == SHEETS, ('sheet names or order changed', list(self.path))
        self.xml = {n: T(p) for n, p in self.path.items()}
        self.ss = re.findall(r'<si>(.*?)</si>|<si/>', T('xl/sharedStrings.xml'), re.S)
        self.ss_xml = T('xl/sharedStrings.xml')
        self.story = story_styles(T('xl/styles.xml'))                    # colour -> cell style number, for X/Y views
        self.fonts = cell_fonts(T('xl/styles.xml'))                      # cell style number -> (size, name, own colour) for rich text

    def raw(self, attrs, body):
        """inner XML of a text cell (rich-text runs included), or None for numbers, formulas and blanks"""
        if body is None or re.search(r'<f[ >/]', body): return None
        if 't="s"' in attrs: return self.ss[int(re.search(r'<v>(\d+)</v>', body).group(1))]
        return body if 't="inlineStr"' in attrs else None

    def value(self, attrs, body):
        if body is None: return None
        r = self.raw(attrs, body)
        if r is not None: return plain(r)
        v = re.search(r'<v>(.*?)</v>', body, re.S)
        return html.unescape(v.group(1)) if v else None

    def rows(self, sheet):
        for r, _, body in ROW.findall(self.xml[sheet]):
            yield int(r), {c: self.value(a, b or None) for c, _, a, b in CELL.findall(body)}


def plain(x): return html.unescape(''.join(re.findall(r'<t(?: [^>]*)?>(.*?)</t>', x, re.S)))
def day(v):
    import datetime
    return str(datetime.date(1899, 12, 30) + datetime.timedelta(int(float(v)))) if v and re.fullmatch(r'[\d.]+', v) else v


def pointers(b):
    """last processed email rows, per job, read from the workbook itself"""
    out = {}
    for s in ('Economy', 'Sector'):
        out[s] = {r['B'].split()[0]: int(r['D']) for _, r in b.rows(s) if r.get('B') in SHEETS[:2] and re.fullmatch(r'\d+', r.get('D') or '')}
    z = {n: r.get('Z') or '' for n, r in b.rows('ConsolidatedView') if n < 6}
    x = re.findall(r'(?:Col X is processed to )?Ambit Emails row (\d+)', z[1] + ' ' + z[3])
    out['ConsolidatedView'] = {'Ambit': max(map(int, x)), 'MOSL': int(re.search(r'MOSL Emails row (\d+)', z[1]).group(1))}
    return out


def pending(path, ambit=None, mosl=None):
    b = Book(path); p = pointers(b)
    start = {'Ambit': ambit or min(v['Ambit'] for v in p.values()), 'MOSL': mosl or min(v['MOSL'] for v in p.values())}
    where = {r['D'].strip(): n for n, r in b.rows('ConsolidatedView') if n > 8 and r.get('D')}
    out = {'pointers': p, 'rows': []}
    for s in SHEETS[:2]:
        k = s.split()[0]
        for n, r in b.rows(s):
            if n > start[k] and n > 1 and (r.get('D') or r.get('E')):
                t = (r.get('A') or '').strip()
                out['rows'].append({'sheet': s, 'row': n, 'ticker': t, 'cv_row': where.get(t), 'date': day(r.get('B')),
                                    'name': r.get('C'), 'theme': r.get('D'), 'factors': r.get('E')})
    return out


# ---- colours and bold in columns X and Y ----
RGB = {'green': '<color rgb="FF00B050"/>', 'red': '<color rgb="FFFF0000"/>', 'black': '<color theme="1"/>'}


def story_styles(styles):
    """the workbook's own wrapped, unfilled, not bold cell styles with green, red and black text"""
    part = lambda tag: re.search(r'<%s[ >].*?</%s>' % (tag, tag), styles, re.S).group(0)
    fonts = re.findall(r'<font>.*?</font>|<font/>', part('fonts'), re.S); out = {}
    for n, x in enumerate(re.findall(r'<xf [^>]*?/>|<xf .*?</xf>', part('cellXfs'), re.S)):
        f = fonts[int(re.search(r'fontId="(\d+)"', x).group(1))]
        if all(k in x for k in ('fillId="0"', 'borderId="0"', 'numFmtId="0"', 'wrapText="1"', 'horizontal="left"', 'vertical="top"')) \
                and '<b/>' not in f and '<sz val="11"/>' in f:
            for k, c in RGB.items():
                if c in f: out.setdefault(k, str(n))
    assert set(out) == set(RGB), ('green, red and black story styles not all found', out)
    return out


def cell_fonts(styles):
    part = lambda tag: re.search(r'<%s[ >].*?</%s>' % (tag, tag), styles, re.S).group(0)
    fonts = re.findall(r'<font>.*?</font>|<font/>', part('fonts'), re.S); out = {}
    for n, x in enumerate(re.findall(r'<xf [^>]*?/>|<xf .*?</xf>', part('cellXfs'), re.S)):
        f = fonts[int(re.search(r'fontId="(\d+)"', x).group(1))]; g = lambda tag: (re.findall(r'<%s [^>]*/>' % tag, f) or [''])[0]
        out[str(n)] = (g('sz'), g('name').replace('<name', '<rFont') + g('family') + g('scheme'), g('color') or RGB['black'])
    return out


def stance(text):
    """green, red or black from the opening words; None if the text does not open with a stance"""
    if re.match(r"\W*not rated\b", text, re.I): return "black"
    m = re.match(r'\W*((?:cautiously |moderately |broadly )?(mixed|neutral|positive|negative)\b[^:;.,]{0,40})', text, re.I)
    if not m: return None
    h, first = m.group(1).lower(), m.group(2).lower()
    if first in ('mixed', 'neutral'):
        k = re.search(r'(?:lean\w*|to|bias\w*|but)[ -]+(?:the |moderately |cautiously |slightly )?(positive|negative)', h)
        return {'positive': 'green', 'negative': 'red'}[k.group(1)] if k else 'black'
    if 'positive' in h and 'negative' in h: return None                  # "Positive for long term but Negative for short": Sudhir's choice
    return 'green' if first == 'positive' else 'red'


STORYFONT = ('<sz val="11"/>', '<rFont val="Aptos Narrow"/><family val="2"/><scheme val="minor"/>', RGB['black'])


def runs(text, segs, bold, font=STORYFONT):
    """rich text: segs = [(end, colour)], bold = [(start, end)]"""
    cuts = sorted({0, len(text)} | {e for e, _ in segs} | {x for s in bold for x in s}); out = ''
    for a, b in zip(cuts, cuts[1:]):
        col = next(c for e, c in segs if a < e); w = any(s <= a < e for s, e in bold)
        out += '<r><rPr>%s%s%s%s</rPr><t xml:space="preserve">%s</t></r>' % ('<b/>' if w else '', font[0], font[2] if col == 'black' else RGB[col], font[1], esc(text[a:b]))
    return out


def tones(text, base, neg_first=False):
    """[(end, colour)] for one view (Sudhir, 24-Dec-2026). Green story: "However" part red. Red story: "However" part green.
    Black (plain Neutral or Mixed): "However" part red, or with neg_first the opening red and the "However" part green. The key debate is always red."""
    h, d = text.find('However'), text.find('The key debate is')
    if d < 0: return [(len(text), base)], None
    m = re.search(r'[.?](?= |$)', text[d:]); end = m.end() + d if m else len(text)
    if h < 0 or h > d: h = d
    a, c = {'green': ('green', 'red'), 'red': ('red', 'green'), 'black': ('red', 'green') if neg_first else ('black', 'red')}[base]
    return [(e, k) for e, k in ((h, a), (d, c), (end, 'red'), (len(text), base)) if e], (d, end)


def story(b, raw, at, v):
    """(cell attributes, value to write, remark) for a new X or Y text; the marks are explained at the top"""
    if not v: return at, v, None
    neg = v.startswith('{neg-first}'); text, bold, own = marks(v[11:] if neg else v); col = stance(text); note = None
    if col is None:
        s = re.search(r'\bs="(\d+)"', at); col = {x: k for k, x in b.story.items()}.get(s.group(1) if s else None, 'black')
        note = 'no plain stance in the opening words: colour %s kept' % col
    at = re.sub(r'\bs="\d+"', 's="%s"' % b.story[col], at) if re.search(r'\bs="', at) else at + ' s="%s"' % b.story[col]
    segs, debate = tones(text, col, neg)
    if debate: bold.append(debate)
    else: note = 'no key debate'
    return at, '\0rich' + runs(text, override(segs, own), bold), note


def marked(b, at, v):
    """value to write for an Economy or Sector cell; a text without marks is returned as it is"""
    if not isinstance(v, str) or not re.search(r'\*\*|\[\[|\{\{|^\{story:', v): return v
    m = re.match(r'\{story:(green|red|black|neg-first)\}', v); text, bold, own = marks(v[m.end():] if m else v)
    segs = [(len(text), 'black')]
    if m:
        segs, debate = tones(text, 'black' if m.group(1) == 'neg-first' else m.group(1), m.group(1) == 'neg-first')
        assert debate, 'story without "The key debate is": ' + text[:60]
        bold.append(debate)
    s = re.search(r'\bs="(\d+)"', at)
    return '\0rich' + runs(text, override(segs, own), bold, b.fonts[s.group(1)] if s else STORYFONT)


def marks(v):
    """(plain text, bold spans, {(start, end): colour}) of a text with **, [[ ]] and {{ }}"""
    text, bold, own, start, on = '', [], {}, {}, None
    for tok in re.split(r'(\*\*|\[\[|\]\]|\{\{|\}\})', v):
        n = len(text)
        if tok == '**':
            if on is None: on = n
            else: bold.append((on, n)); on = None
        elif tok in ('[[', '{{'): start[tok] = n
        elif tok in (']]', '}}'): own[(start.pop({']]': '[[', '}}': '{{'}[tok]), n)] = 'red' if tok == ']]' else 'green'
        else: text += tok
    assert on is None and not start, 'unpaired marks in: ' + v[:60]
    return text, bold, own


def override(segs, own):
    """split the rule's colours where a marked sentence has its own"""
    if not own: return segs
    cuts = sorted({e for e, _ in segs} | {x for s in own for x in s} - {0})
    return [(e, next((k for (s, f), k in own.items() if s < e <= f), next(k for x, k in segs if e <= x))) for e in cuts]


def recolour(src, dst, every=False):
    """change only the style number of X/Y story cells; the text stays as it is"""
    b = Book(src); back = {s: k for k, s in b.story.items()}; done, left = [], []
    names = {n: (r.get('D') or r.get('B') or r.get('A') or '').strip() for n, r in b.rows('ConsolidatedView')}
    def f(m):
        c, r, at, body = m.groups(); raw = b.raw(at, body or None) if c in ('X', 'Y') and int(r) > 8 else None
        if not raw or '<r>' in raw: return m.group(0)
        text, sty = plain(raw), re.search(r'\bs="(\d+)"', at); now, want = back.get(sty.group(1)) if sty else None, stance(text)
        if now is None or want is None or now == want: return m.group(0)
        row = {'cell': c + r, 'name': names[int(r)], 'opens': text[:45], 'from': now, 'to': want}
        if not every and {now, want} != {'green', 'red'}: left.append(row); return m.group(0)
        done.append(row); return m.group(0).replace(sty.group(0), 's="%s"' % b.story[want], 1)
    new = CELL.sub(f, b.xml['ConsolidatedView'])
    with zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED) as o:
        for i in b.z.infolist():
            old = b.z.read(i.filename); o.writestr(i, new.encode('utf-8') if i.filename == b.path['ConsolidatedView'] else old)
    return done, left


def cellxml(ref, style, v, rich):
    """rich: stores a coloured text and returns its shared-string number"""
    s = ' s="%s"' % style if style else ''
    if v is None or v == '': return '<c r="%s"%s/>' % (ref, s)
    if isinstance(v, int): return '<c r="%s"%s><v>%d</v></c>' % (ref, s, v)
    if v.startswith('\0rich'): return '<c r="%s"%s t="s"><v>%d</v></c>' % (ref, s, rich(v[5:]))
    return '<c r="%s"%s t="inlineStr"><is><t xml:space="preserve">%s</t></is></c>' % (ref, s, esc(v))


def height(attrs, vals):
    n = max([1] + [sum(max(1, math.ceil(len(l) / WIDTH.get(c, 90))) for l in str(v).split('\n')) for c, v in vals.items() if v])
    a = re.sub(r'\s*(?:ht|customHeight)="[^"]*"', '', attrs)
    return a + ' ht="%.2f" customHeight="1"' % min(409, 12.75 * n)       # 409 is Excel's limit


def apply(src, edits, dst):
    b = Book(src); E = json.load(open(edits, encoding='utf-8')) if isinstance(edits, str) else edits
    new = {}; wb = b.wb; report = []; added = []

    def rich(x): added.append(x); return len(b.ss) + len(added) - 1

    for sheet in {**E.get('cells', {}), **E.get('delete', {}), **E.get('insert', {})}:
        assert sheet in EDITABLE, 'not an editable sheet: ' + sheet
        cells = dict(E.get('cells', {}).get(sheet, {})); gone = set(E.get('delete', {}).get(sheet, [])); ins = E.get('insert', {}).get(sheet, [])
        assert not (gone or ins) or sheet != 'ConsolidatedView', 'no row inserts or deletes in ConsolidatedView'
        xml = b.xml[sheet]; rows = [(int(r), a, body) for r, a, body in ROW.findall(xml)]; byrow = {r: (a, body) for r, a, body in rows}
        if sheet == 'ConsolidatedView' and any(':' in k for k in cells):
            where = {}
            for n, r in b.rows(sheet):
                t = (r.get('D') or r.get('B') or r.get('A') or '').strip()
                if n > 8 and t: where.setdefault(t, []).append(n)
            for k in [k for k in cells if ':' in k]:
                c, t = k.split(':', 1); at = where.get(t.strip(), [])
                assert len(at) == 1, 'ticker or title found %d times in ConsolidatedView: %s' % (len(at), t)
                assert c + str(at[0]) not in cells, 'given twice: ' + k
                cells[c + str(at[0])] = cells.pop(k)
        todo = {}
        for ref, v in cells.items():
            c, r = re.fullmatch(r'([A-Z]+)(\d+)', ref).groups()
            assert EDITABLE[sheet] is None or c in EDITABLE[sheet], 'column not editable: ' + ref
            assert not (sheet == 'ConsolidatedView' and int(r) < 9 and c != 'Z'), 'header area: ' + ref
            assert int(r) in byrow and int(r) not in gone, 'no such row: ' + ref
            todo.setdefault(int(r), {})[c] = v
        out = []; count = 0

        def emit(attrs, items):                                          # items: [(col, attrs, body, newvalue or Ellipsis)]
            nonlocal count
            count += 1; n = count if gone or ins else rownum; s = ''
            for c, at, body, v in items:
                at = re.sub(r'\s*r="[^"]*"', '', at); ref = c + str(n)
                if v is Ellipsis: s += '<c r="%s"%s%s' % (ref, at, '/>' if body is None else '>%s</c>' % body)
                else: s += cellxml(ref, (re.search(r's="(\d+)"', at) or [0, ''])[1], v, rich)
            out.append('<row r="%d"%s>%s</row>' % (n, attrs, s))

        def build(attrs, body, change, blank=False):
            items = {c: (at, bd if at.strip() and bd else None) for c, _, at, bd in CELL.findall(body)}
            for c in change: items.setdefault(c, ('', None))
            res = []
            for c in sorted(items, key=colnum):
                at, bd = items[c]
                if c in change:
                    assert not (bd and re.search(r'<f[ >/]', bd)), 'formula cell: %s%s' % (c, rownum)
                    v = change[c]; raw = b.raw(at, bd)
                    if sheet == 'ConsolidatedView' and c in ('X', 'Y'):
                        at, v, said = story(b, raw, at, v)
                        if said: report.append('%s%d %s' % (c, rownum, said))
                    else:
                        m = re.match(r'\{like:([A-Z]+)(\d+)\}', v) if isinstance(v, str) else None
                        if m:                                            # take the cell format of another cell of this sheet
                            st = next(re.search(r'\bs="\d+"', x).group(0) for c2, _, x, _ in CELL.findall(byrow[int(m.group(2))][1]) if c2 == m.group(1))
                            at = re.sub(r'\bs="\d+"', '', at) + ' ' + st; v = v[m.end():]
                        v = marked(b, at, v)
                    res.append((c, at, bd, v))
                else: res.append((c, at, bd, None if blank else Ellipsis))
            if sheet != 'ConsolidatedView' and change:
                vals = {c: (b.value(at, bd) if v is Ellipsis else plain(v) if str(v).startswith('\0rich') else v) for c, at, bd, v in res}
                attrs = height(attrs, vals)
            emit(attrs, res)

        for i in ins: assert i['after'] in byrow and i['like'] in byrow, i
        for rownum, attrs, body in rows:
            if rownum not in gone: build(attrs, body, todo.get(rownum, {}))
            for i in ins:
                if i['after'] == rownum:
                    a, bd = byrow[i['like']]; build(a, bd, i['values'], blank=True)
        i0, i1 = xml.index('<sheetData>') + 11, xml.index('</sheetData>')
        xml = xml[:i0] + ''.join(out) + xml[i1:]
        if gone or ins:
            xml = re.sub(r'<dimension ref="[^"]+"/>', '<dimension ref="A1:G%d"/>' % count, xml, count=1)
            wb = re.sub(sheet + r'!\$A\$1:\$G\$\d+', lambda m: '%s!$A$1:$G$%d' % (sheet, count), wb)
        new[b.path[sheet]] = xml
    if wb != b.wb: new['xl/workbook.xml'] = wb
    if added:                                                            # old strings keep their numbers; new ones go at the end
        x = b.ss_xml; i = x.rindex('</sst>'); x = x[:i] + ''.join('<si>%s</si>' % t for t in added) + x[i:]
        x = re.sub(r'\bcount="(\d+)"', lambda m: 'count="%d"' % (int(m.group(1)) + len(added)), x, count=1)
        new['xl/sharedStrings.xml'] = re.sub(r'\buniqueCount="\d+"', 'uniqueCount="%d"' % (len(b.ss) + len(added)), x, count=1)
    with zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED) as o:
        for i in b.z.infolist(): o.writestr(i, new[i.filename].encode('utf-8') if i.filename in new else b.z.read(i.filename))
    return report


# ---- checks: same parsing rules as the website's AnalystViewService ----
SECTIONS = [('BOTTOM LINE', 'bottom'), ('MARKET IN A NUTSHELL', 'nutshell'), ('CRITICAL POINTS', 'points'), ('KEY INDICATORS', 'dash'),
            ('SECTOR SCOREBOARD', 'score'), ('SECTOR DETAIL', 'detail'), ('CHANGE LOG', 'skip'), ('SOURCE COVERAGE', 'skip')]
SHORT = re.compile(r'[₹$~%]|\bbps?\b|YoY|QoQ|\bMOSL\b|EBITDA|\d[–-]\d|\bRs\b|\bCAGR\b|\bEPS\b|\d+x\b')


def parse(b, sheet):
    sec = None; out = {'bottom': 0, 'nutshell': [], 'points': [], 'dash': 0, 'score': [], 'detail': [], 'spoken': [], 'asof': None}
    for n, r in b.rows(sheet):
        a, t, c = (r.get(x) or '' for x in 'ABC')
        if not t: continue
        if t.lower() == 'as of': out['asof'] = c; continue
        head = re.split(r'\s+[—–-]\s+', t)[0]
        if not a and not c and head == head.upper() and re.search('[A-Z]', head):
            sec = next((v for k, v in SECTIONS if t.upper().startswith(k)), 'skip' if 'SUMMARY' in t.upper() else sec); continue
        if sec in (None, 'skip') or a == '#': continue
        rank = int(float(a)) if re.fullmatch(r'\d+(\.0)?', a) else None
        if sec == 'bottom' and t.lower() == 'view': out['bottom'] = len(c); out['spoken'].append((n, c))
        elif sec == 'dash' and t.lower() != 'indicator': out['dash'] += 1
        elif rank is not None and sec in out:
            out[sec].append((rank, n, t, r))
            if sec in ('nutshell', 'score'): out['spoken'].append((n, c))
        elif t == 'Latest reading' or (sheet == 'Sector' and t == 'Read-through'): out['spoken'].append((n, c))
    return out


def check(before, after):
    import openpyxl
    A, B = Book(before), Book(after); bad = []; note = []
    diff = [n for n in A.z.namelist() if A.z.read(n) != B.z.read(n)] if A.z.namelist() == B.z.namelist() else ['part list differs']
    allowed = {B.path[s] for s in EDITABLE} | {'xl/workbook.xml', 'xl/styles.xml'}
    if B.ss[:len(A.ss)] == A.ss: allowed.add('xl/sharedStrings.xml')     # only additions at the end
    if set(diff) - allowed: bad.append(('unexpected parts changed', diff))
    for k in SHEETS:
        n = len(re.findall(r'<is>(?:(?!</is>).)*?<r>', B.xml[k], re.S))
        if n: bad.append((k, n, 'coloured cells stored inside the sheet: the website would shift their columns'))
    f = lambda b: re.findall(r'<c r="([A-Z]+\d+)"[^>]*><f', b.xml['ConsolidatedView'])
    if f(A) != f(B): bad.append(('ConsolidatedView formulas', len(f(A)), len(f(B))))
    e, s = parse(B, 'Economy'), parse(B, 'Sector'); seq = lambda x: [i[0] for i in x] == list(range(1, len(x) + 1))
    if not e['bottom'] or not e['nutshell'] or not e['dash']: bad.append(('Economy section missing', e['bottom'], len(e['nutshell']), e['dash']))
    for k, x in (('nutshell', e['nutshell']), ('points', e['points']), ('scoreboard', s['score']), ('detail', s['detail'])):
        if not x or not seq(x): bad.append((k, 'ranks not 1,2,3...', [i[0] for i in x]))
    for r, n, t, v in e['points']:
        if v.get('D') not in ('Critical', 'High', 'Medium', 'Low'): bad.append(('Economy importance', n, v.get('D')))
    for r, n, t, v in s['score']:
        if v.get('F') not in ('Improving', 'Stable', 'Mixed', 'Weakening'): bad.append(('Sector trend', n, v.get('F')))
    if [i[2] for i in s['score']] != [i[2] for i in s['detail']]: bad.append(('scoreboard and detail names differ',))
    old = {(k, n): t for k in ('Economy', 'Sector') for n, t in parse(A, k)['spoken']}; seen = set(old.values())
    for k, p in (('Economy', e), ('Sector', s)):
        for n, t in p['spoken']:
            h = SHORT.findall(t)
            if h and t not in seen: note.append((k, n, 'not audio-friendly', sorted(set(h))))
    a, c = ({n: r for n, r in b.rows('ConsolidatedView')} for b in (A, B)); changed = 0
    H = c[1]
    if H.get('D') != 'Ticker' or 'AMBIT Consolidated View' != H.get('X') or 'MOSL Consolidated View' != H.get('Y'): bad.append(('ConsolidatedView headers',))
    for n, r in c.items():
        for col in 'XY':
            t = r.get(col)
            if n < 9 or not t or t == a.get(n, {}).get(col): continue
            changed += 1; w = (col + str(n), r.get('D') or r.get('B') or r.get('A'))
            if t.count('The key debate is') != 1: note.append(w + ('needs exactly one "The key debate is"',))
            if 'However' not in t.split('The key debate is')[0]: note.append(w + ('no "However" before the debate',))
            if '\n' in t: bad.append(w + ('line break',))
            if re.search(r'\bAmbit\b|\bMOSL\b|MOFSL|Motilal', t, re.I): bad.append(w + ('broker named',))
            if re.search(r'(?:₹|Rs\.? ?)[\d.,]+ ?(?:b|bn|billion|trn|trillion)\b', t): note.append(w + ('rupee amount not in Cr',))
    openpyxl.load_workbook(after, read_only=True).close()
    print('parts changed:', diff); print('X/Y cells changed:', changed)
    print('Economy: as of %s, %d nutshell, %d points, %d indicators' % (e['asof'], len(e['nutshell']), len(e['points']), e['dash']))
    print('Sector: as of %s, %d sectors, %d detail blocks' % (s['asof'], len(s['score']), len(s['detail']))); print('pointers:', pointers(B))
    for x in note: print('LOOK AT', *x)
    for x in bad: print('FAIL', *x)
    print('RESULT', 'FAILED' if bad else 'OK'); return not bad


def main(a):
    J = lambda o: print(json.dumps(o, ensure_ascii=False, indent=1))
    if a[0] == 'pending':
        o = dict(zip(a[2::2], map(int, a[3::2]))); J(pending(a[1], o.get('--ambit'), o.get('--mosl')))
    elif a[0] == 'show':
        keep = ('A', 'B', 'C', 'D', 'X', 'Y', 'Z', 'AA') if a[2] == 'ConsolidatedView' else tuple('ABCDEFG')
        J({n: {c: v for c, v in r.items() if c in keep and v} for n, r in Book(a[1]).rows(a[2]) if int(a[3]) <= n <= int(a[4])})
    elif a[0] == 'apply':
        assert a[1] != a[3], 'write to a new file'; print('\n'.join(apply(a[1], a[2], a[3])) or 'written');
    elif a[0] == 'recolour':
        assert a[1] != a[2], 'write to a new file'; J(dict(zip(('changed', 'other cells off the rule'), recolour(a[1], a[2], '--all' in a))))
    elif a[0] == 'check': sys.exit(0 if check(a[1], a[2]) else 1)


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    main(sys.argv[1:]) if len(sys.argv) > 2 else print(__doc__)
