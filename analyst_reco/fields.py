"""Front-page fields of a broker report: rating, CMP, target, market cap, date, analysts, valuation basis."""
import re
from datetime import datetime

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
MON3 = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
RATINGS = {
    "BUY": "Buy", "SELL": "Sell", "NEUTRAL": "Neutral", "HOLD": "Hold", "ADD": "Add", "REDUCE": "Reduce",
    "ACCUMULATE": "Accumulate", "NOT RATED": "Not Rated", "NR": "Not Rated", "UNDER REVIEW": "Under Review",
    "UR": "Under Review", "OUTPERFORM": "Outperform", "UNDERPERFORM": "Underperform", "SUBSCRIBE": "Subscribe",
}
RATING_ALT = r"(BUY|SELL|NEUTRAL|HOLD|ADD|REDUCE|ACCUMULATE|NOT RATED|UNDER REVIEW|OUTPERFORM|UNDERPERFORM|SUBSCRIBE)"
NUM = r"([\d,]+(?:\.\d+)?)"
CUR = r"(?:Rs\.?|INR|₹)"
NOT_NAME = re.compile(r"\b(Key|Financials?|Source|Stock|Research|Ambit|Capital|Company|Estimates|Performance|Information|"
                      r"Securities|Sector|Rating|Price|Target|Update|Result|Analysts?|Associate|Limited|Ltd)\b", re.I)


def num(s):
    if s is None:
        return None
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def norm_rating(s):
    if not s:
        return None
    return RATINGS.get(re.sub(r"\s+", " ", s.strip().upper()))


def find_dates(text):
    """Every full date in text as (position, datetime), in text order."""
    pats = [
        (rf"\b(\d{{1,2}})\s*(?:st|nd|rd|th)?\s*\n?\s*(?:st|nd|rd|th)?\s*({MONTHS}),?\s+(20\d\d)\b", "dmy"),
        (rf"\b({MONTHS})\s+(\d{{1,2}}),?\s+(20\d\d)\b", "mdy"),
        (rf"\b(\d{{1,2}})[-\s]({MON3})[-\s,]+(20\d\d)\b", "dmy3"),
    ]
    out = []
    for rx, kind in pats:
        for m in re.finditer(rx, text, re.I):
            try:
                if kind == "dmy":
                    d = datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%d %B %Y")
                elif kind == "mdy":
                    d = datetime.strptime(f"{m.group(2)} {m.group(1)} {m.group(3)}", "%d %B %Y")
                else:
                    d = datetime.strptime(f"{m.group(1)} {m.group(2)[:3]} {m.group(3)}", "%d %b %Y")
            except ValueError:
                continue
            out.append((m.start(), d))
    return sorted(out)


def find_date(text, window=None):
    """First date in text, inside window (start, end) when given."""
    for _, d in find_dates(text):
        if window is None or window[0] <= d <= window[1]:
            return d
    return None


def valuation_basis(text):
    """Short valuation basis, e.g. '25x FY28E EPS', 'SoTP', 'DCF'."""
    t = re.sub(r"\s+", " ", text)
    t = re.sub(r"\((?:earlier|vs\.?|from)[^)]{0,30}\)\s*", "", t, flags=re.I)
    m = re.search(r"(\d+(?:\.\d+)?\s?x\s+(?:(?:its|our|the|of|on|a|avg\.?|average|core|consol(?:idated)?\.?|standalone|adj\.?|"
                  r"Sep(?:t)?\.?|Sept|Mar(?:ch)?\.?|Dec\.?|Jun(?:e)?\.?|FY\d\dE?|CY\d\dE?|\d\dE|1[- ]year|one[- ]year|"
                  r"12[- ]?m(?:onth)?|forward|fwd|rolling|blended|NTM|1-yr|two-year|2-year|H\dFY\d\dE?)\s+){0,6}"
                  r"(?:EPS|P/E|PE|EV/EBITDA|EBITDA|ABV|BV|BVPS|P/B|P/BV|P/ABV|EV|EVPS|IEV|earnings|book|core EPS|PAT))", t, re.I)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()
    if re.search(r"\bSOTP\b|sum[- ]of[- ](?:the[- ])?parts", t, re.I):
        return "SoTP"
    if re.search(r"\bDCF\b", t):
        return "DCF"
    return None


def _names_before_emails(text, domain):
    """'Name Surname (x@domain)' or 'Name Surname\\n x@domain' -> names in order."""
    names = []
    for m in re.finditer(rf"([A-Z][A-Za-z\.'’]+(?:[ \t]+[A-Z][A-Za-z\.'’]+){{0,3}}(?:,\s*CFA)?)(?:\s*-\s*(?i:Research analyst)\s*\(|\s*\(|\s+)"
                         rf"\s*[\w\.\-]+@(?i:{domain})", text):
        n = m.group(1).strip()
        n = re.sub(r"^(Research analyst:?|Research Analysts?|Analyst:?)\s*", "", n, flags=re.I)
        if n and n not in names:
            names.append(n)
    return names


# ------------------------------------------------------------------ brokers

def mosl(p1):
    r = {}
    t = re.sub(r"[ \t]+", " ", p1)
    m = re.search(r"CMP:?\s*" + CUR + r"?\s*" + NUM, t, re.I); r["price"] = num(m.group(1)) if m else None
    m = re.search(r"\bTP:?\s*" + CUR + r"?\s*" + NUM, t, re.I); r["target"] = num(m.group(1)) if m else None
    m = re.search(r"\bTP:?\s*" + CUR + r"?\s*[\d,\.]+\s*(?:\([^)]*\))?\s*" + RATING_ALT, t, re.I)
    if not m:
        m = re.search(r"CMP:?[^\n]*?\b" + RATING_ALT + r"\b", t, re.I)
    r["reco"] = norm_rating(m.group(1)) if m else None
    m = re.search(r"M\.?\s*Cap\.?\s*\(INR\s*b\)\s*/\s*\(USD\s*b\)\s*" + NUM, t, re.I)
    r["mcap_cr"] = num(m.group(1)) * 100 if m else None
    r["analysts"] = _names_before_emails(t, r"motilaloswal\.com")
    return r


def ambit(p1):
    r = {}
    t = re.sub(r"[ \t]+", " ", p1)
    m = re.search(r"CMP\s*(?:\(" + CUR + r"\))?\s*:?\s*" + CUR + r"?\s*" + NUM, t, re.I); r["price"] = num(m.group(1)) if m else None
    m = re.search(r"\bTP\s*(?:\((?:Rs|INR|₹|12\s*M)[^)]*\))?\s*:?\s*" + CUR + r"?\s*" + NUM, t, re.I)
    r["target"] = num(m.group(1)) if m else None
    m = re.search(r"^\s*" + RATING_ALT + r"\s*$", t, re.I | re.M)
    r["reco"] = norm_rating(m.group(1)) if m else None
    m = re.search(r"Mcap\s*\((?:Rs|INR|₹)?\s*bn[^)]*\)\s*:?\s*" + CUR + r"?\s*" + NUM, t, re.I)
    r["mcap_cr"] = num(m.group(1)) * 100 if m else None
    if r["mcap_cr"] is None:
        m = re.search(r"Mcap\s*\((?:Rs|INR|₹)?\s*(?:cr|crore)[^)]*\)\s*:?\s*" + CUR + r"?\s*" + NUM, t, re.I)
        r["mcap_cr"] = num(m.group(1)) if m else None
    names = []
    m = re.search(r"Research Analysts?\s*\n(.*?)(?:\n\s*\n|Source|$)", p1, re.S)
    if m:
        for line in m.group(1).split("\n"):
            line = line.strip()
            if not line or "@" in line or re.search(r"\d{3}", line):
                continue
            if re.match(r"^[A-Z][A-Za-z\.'’]+(?: [A-Z][A-Za-z\.'’]+){0,3}(?:, CFA)?$", line) and line not in names:
                names.append(line)
            if len(names) >= 5:
                break
    r["analysts"] = names or _names_before_emails(t, r"ambit\.co")
    return r


def _pl_names(p1):
    """PL puts names on the first line and e-mails (firstlast@plindia.com) on the next."""
    first = next((l for l in p1.split("\n") if l.strip()), "")
    toks = first.split()
    emails = [re.sub(r"[^a-z]", "", e.lower()) for e in re.findall(r"([\w\.]+)@plindia\.com", p1)]
    if not toks or "@" in first or len(toks) > 14:
        return []
    names, i = [], 0
    for e in dict.fromkeys(emails):
        for j in range(i + 1, min(len(toks), i + 4) + 1):
            if re.sub(r"[^a-z]", "", "".join(toks[i:j]).lower()) == e:
                names.append(" ".join(toks[i:j])); i = j
                break
    if not names:
        names = [" ".join(toks[k:k + 2]) for k in range(0, len(toks), 2)]
    return names


def pl(p1):
    r = {}
    t = re.sub(r"[ \t]+", " ", p1)
    m = re.search(r"R\s*A\s*T\s*I\s*N\s*G\s*:?\s*([A-Z][A-Z ]*?)\s*\|\s*C\s*M\s*P\s*:?\s*" + CUR + r"\s*" + NUM +
                  r"\s*\|\s*T\s*P\s*:?\s*" + CUR + r"\s*" + NUM, t, re.I)
    if m:
        r["reco"], r["price"], r["target"] = norm_rating(m.group(1)), num(m.group(2)), num(m.group(3))
    else:
        r["reco"] = r["price"] = r["target"] = None
    m = re.search(r"Market Cap\s*" + CUR + r"\s*" + NUM + r"\s*(bn|mn|cr)", t, re.I)
    r["mcap_cr"] = num(m.group(1)) * {"bn": 100, "mn": 0.1, "cr": 1}[m.group(2).lower()] if m else None
    r["analysts"] = _pl_names(p1)
    return r


def axis(p1):
    r = {}
    t = re.sub(r"[ \t]+", " ", p1)
    m = re.search(r"CMP\s*\(Rs\.?\)\s*" + NUM, t, re.I); r["price"] = num(m.group(1)) if m else None
    m = re.search(r"Target Price\s*\n?\s*" + CUR + r"?\s*" + NUM, t, re.I); r["target"] = num(m.group(1)) if m else None
    m = re.search(r"^\s*" + RATING_ALT + r"\s*$", t, re.I | re.M)
    r["reco"] = norm_rating(m.group(1)) if m else None
    m = re.search(r"Market cap\s*\((?:Rs\.?\s*)?Cr\)\s*" + NUM, t, re.I)
    v = m.group(1) if m else None
    if v and re.fullmatch(r"\d{1,3}(?:\.\d{3})+", v):
        v = v.replace(".", "")            # '70.171' typed with a dot for the thousands comma
    r["mcap_cr"] = num(v)
    names = []
    for m in re.finditer(r"([A-Z][A-Za-z\.'’]+(?: [A-Z][A-Za-z\.'’]+){0,3})\s*\n\s*Research (?:Analyst|Associate)", p1):
        n = m.group(1).strip()
        if n not in names:
            names.append(n)
    r["analysts"] = names
    return r


PARSERS = {"MOSL": mosl, "AMBIT": ambit, "PL": pl, "AXIS": axis}


def front_page(broker, pages, window=None):
    if not pages:
        return {}
    r = PARSERS[broker](pages[0])
    if (r.get("price") is None or r.get("target") is None) and len(pages) > 1:
        r2 = PARSERS[broker](pages[0] + "\n" + pages[1])     # stock box on page 2 in some split reports
        for k, v in r2.items():
            if r.get(k) in (None, [], "") and v not in (None, [], ""):
                r[k] = v
    r["fwd_multiple"] = valuation_basis("\n".join(pages[:6]))
    r["date"] = find_date(pages[0], window) or (find_date(pages[1], window) if len(pages) > 1 else None)
    r["analysts"] = [n for n in (r.get("analysts") or []) if not NOT_NAME.search(n)]
    return r
