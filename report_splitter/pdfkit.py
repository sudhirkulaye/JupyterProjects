"""PDF helpers on pypdfium2: page text, link annotations (with the text under them), split, checks."""
import ctypes
import hashlib
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as raw


def open_pdf(path):
    return pdfium.PdfDocument(str(path))


def page_texts(doc):
    out = []
    for page in doc:
        tp = page.get_textpage()
        out.append(tp.get_text_range().replace("\r\n", "\n").replace("\r", "\n"))
        tp.close()
    return out


def page_links(doc, index):
    """[(url, text under the link)] for page `index` (0-based), in page order."""
    page = doc[index]
    tp = page.get_textpage()
    out, pos, link = [], ctypes.c_int(0), raw.FPDF_LINK()
    while raw.FPDFLink_Enumerate(page.raw, ctypes.byref(pos), ctypes.byref(link)):
        act = raw.FPDFLink_GetAction(link)
        if not act:
            continue
        n = raw.FPDFAction_GetURIPath(doc.raw, act, None, 0)
        if n <= 1:
            continue
        buf = ctypes.create_string_buffer(n)
        raw.FPDFAction_GetURIPath(doc.raw, act, buf, n)
        r = raw.FS_RECTF()
        raw.FPDFLink_GetAnnotRect(link, ctypes.byref(r))
        under = tp.get_text_bounded(r.left, r.bottom, r.right, r.top).replace("\r\n", " ").replace("\n", " ")
        url = buf.value.decode("latin-1").strip().replace(" ", "%20")
        out.append((url, under.strip()))
    tp.close()
    return out


def split(src, first, last, dest):
    """Copy pages first..last (1-based, inclusive) of src into a new PDF at dest."""
    s = open_pdf(src)
    d = pdfium.PdfDocument.new()
    d.import_pages(s, list(range(first - 1, last)))
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    d.save(str(dest))
    d.close(); s.close()


def is_pdf(data: bytes):
    return b"%PDF-" in data[:1024]


def page_count(path):
    try:
        d = open_pdf(path)
        n = len(d)
        d.close()
        return n
    except Exception:
        return -1


def first_text(path, pages=2):
    try:
        d = open_pdf(path)
        t = "\n".join(page_texts(d)[:pages])
        d.close()
        return t
    except Exception:
        return ""


def sha1(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def text_sig(path):
    """Signature of a PDF's content (page count + first two pages' text) to spot a report already saved."""
    t = " ".join(first_text(path).split())[:3000]
    return f"{page_count(path)}|{hashlib.sha1(t.encode('utf-8', 'ignore')).hexdigest()}"
