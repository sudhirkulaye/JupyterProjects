"""Per-page text of a PDF (pypdfium2), cached on disk by path, size and mtime."""
import hashlib, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pypdfium2 as pdfium

from config import TEXT_CACHE


def _key(p: Path) -> str:
    st = p.stat()
    return hashlib.sha1(f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()


def extract(p: Path) -> list[str]:
    doc = pdfium.PdfDocument(str(p))
    try:
        out = []
        for page in doc:
            tp = page.get_textpage()
            out.append(tp.get_text_range().replace("\r\n", "\n").replace("\r", "\n"))
            tp.close(); page.close()
        return out
    finally:
        doc.close()


def pages(p) -> list[str]:
    """Text of every page; reads the cache when the file has not changed."""
    p = Path(p)
    TEXT_CACHE.mkdir(parents=True, exist_ok=True)
    c = TEXT_CACHE / (_key(p) + ".json")
    if c.exists():
        return json.loads(c.read_text(encoding="utf-8"))
    try:
        t = extract(p)
    except Exception as e:                    # corrupt / encrypted PDF: empty, the caller flags it
        t = []
        print(f"text extraction failed: {p.name}: {e}", file=sys.stderr)
    c.write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")
    return t


def _warm(p):
    return len(pages(p))


def warm_cache(paths, workers=6):
    with ProcessPoolExecutor(workers) as ex:
        return sum(1 for _ in ex.map(_warm, paths, chunksize=8))


if __name__ == "__main__":
    from config import REPORTS_DIR, QUARTERS
    ps = [p for q in QUARTERS for p in (REPORTS_DIR / q).rglob("*.pdf")]
    print(len(ps), "pdfs"); print(warm_cache(ps), "cached")
