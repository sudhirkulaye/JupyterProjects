"""Record -> AnalystsReco row values, following the sheet's conventions.

Amounts in INR crore, percentages as fractions. Columns by profile:
  corporate: Rev = revenue, EBIT = EBIT (or EBITDA - D&A), EBITDA% = EBITDA margin, ROCE% = RoCE,
             EV/EBIT = EV/EBIT (or EV/EBITDA x EBITDA / EBIT), AUM = AUM (AMCs, brokers)
  bank/nbfc: Rev = NII, EBIT = PAT, EBITDA% = NIM, ROCE% = RoE, EV/EBIT = P/BV, AUM = AUM or loans,
             Cr. Cost%, GNPA%, NNPA%
  realestate, finserv (AMC, exchanges, wealth/broking, fintech):
             Rev = revenue, EBIT = PAT, EBITDA% = PAT / revenue, ROCE% = RoE, EV/EBIT = P/B
  life:      Rev = gross premium (net premium when gross is not given), EBIT = PAT, EBITDA% = VNB margin,
             ROCE% = RoEV, EV/EBIT = P/EV
  (sector conventions agreed with Sudhir on 2026-12-09; IT services stay corporate: EBITDA% = EBITDA margin)
  general:   Rev = premium, EBIT = PAT, EBITDA% = PAT / premium, ROCE% = RoE, EV/EBIT = P/B
"""
YS = ["Y0", "Y1", "Y2"]
Y3 = "Y3"


def _get(rec, metric, y):
    return rec.years.get(metric, {}).get(y)


def series(rec, y):
    """Logical columns (rev, ebit, margin, roce, ev_ebit, aum, credit_cost, gnpa, nnpa, eps) for year y."""
    g = lambda m: _get(rec, m, y)
    p = rec.profile
    out = {"eps": g("eps")}
    if p == "corporate":
        rev, ebitda, dep, ebit = g("revenue"), g("ebitda"), g("dep"), g("ebit")
        if ebitda is not None and dep is not None:
            ebit = ebitda - abs(dep)            # the sheet's EBIT is EBITDA - D&A (some brokers' EBIT rows add other income)
        margin = g("ebitda_margin")
        if margin is None and ebitda is not None and rev:
            margin = ebitda / rev
        ev_ebit = g("ev_ebit")
        if ev_ebit is None and g("ev_ebitda") is not None and ebitda and ebit:
            ev_ebit = g("ev_ebitda") * ebitda / ebit
        mcap = (getattr(rec, "front", None) or {}).get("mcap_cr")
        if ev_ebit is None and g("nd_ebitda") is not None and ebitda and ebit and mcap:
            ev_ebit = (mcap + g("nd_ebitda") * ebitda) / ebit     # no EV multiple printed: EV = Mcap + net debt
        out.update(rev=rev, ebit=ebit, margin=margin, roce=g("roce"), ev_ebit=ev_ebit, aum=g("aum"))
    elif p in ("bank", "nbfc"):
        out.update(rev=g("nii"), ebit=g("pat"), margin=g("nim"), roce=g("roe"), ev_ebit=g("pb") or g("pabv"),
                   aum=g("aum") or g("loans"), credit_cost=g("credit_cost"), gnpa=g("gnpa"), nnpa=g("nnpa"))
    elif p in ("realestate", "finserv"):
        rev, pat = g("revenue"), g("pat")
        out.update(rev=rev, ebit=pat, margin=(pat / rev if pat is not None and rev else None), roce=g("roe"),
                   ev_ebit=g("pb"), aum=g("aum"))
    elif p == "life":
        out.update(rev=g("premium"), ebit=g("pat"), margin=g("vnb_margin"), roce=g("roev"), ev_ebit=g("pev"), aum=g("aum"))
    else:
        prem, pat = g("premium") or g("revenue"), g("pat")
        out.update(rev=prem, ebit=pat, margin=(pat / prem if pat is not None and prem else None), roce=g("roe"),
                   ev_ebit=g("pb"))
    return out


COLS = {  # logical -> sheet header per year index
    "rev": ["Rev Y0", "Rev. Y1", "Rev. Y2"],
    "ebit": ["EBIT Y0", "EBIT Y1", "EBIT Y2"],
    "margin": ["EBITDA% Y0", "EBITDA% Y1", "EBITDA% Y2"],
    "roce": ["ROCE% Y0", "ROCE% Y1", "ROCE% Y2"],
    "ev_ebit": ["EV/EBIT Y0", "EV/EBIT Y1", "EV/EBIT Y2"],
    "aum": ["AUM Y0 (Cr)", "AUM Y1 (Cr)", "AUM Y2 (Cr)"],
    "credit_cost": ["Cr. Cost% Y0", "Cr. Cost% Y1", "Cr. Cost% Y2"],
    "gnpa": ["GNPA% Y0", "GNPA% Y1", "GNPA% Y2"],
    "nnpa": ["NNPA% Y0", "NNPA% Y1", "NNPA% Y2"],
    "eps": ["EPS Y0", "EPS Y1", "EPS Y2"],
}
Y3_COLS = {"rev": "Rev. Y3", "ebit": "EBIT Y3", "margin": "EBITDA% Y3", "eps": "EPS Y3"}


def _r(v, nd):
    return None if v is None else round(v, nd)


ROUND = {"rev": 1, "ebit": 1, "aum": 0, "eps": 2, "margin": 4, "roce": 4, "credit_cost": 4, "gnpa": 4, "nnpa": 4, "ev_ebit": 2}


def to_row(rec, with_y3=False):
    f = rec.front
    row = {
        "Ticker": rec.rf.ticker, "Quarter": rec.rf.quarter_label, "Date": f.get("date"),
        "Mcap (Cr)": _r(f.get("mcap_cr"), 0), "Price": f.get("price"), "Broker": rec.rf.broker,
        "Reco": f.get("reco"), "Target": f.get("target"),
        "Analysts Name": "; ".join(f.get("analysts") or []) or None,
        "Fwd Multiple": f.get("fwd_multiple") or "Not available",   # Sudhir 2026-12-10: method if no multiple, else "Not available"
    }
    for i, y in enumerate(YS):
        s = series(rec, y)
        for k, cols in COLS.items():
            row[cols[i]] = _r(s.get(k), ROUND[k])
    if with_y3:
        s = series(rec, Y3)
        for k, col in Y3_COLS.items():
            row[col] = _r(s.get(k), ROUND[k])
    return row


def y3_present(rec):
    s = series(rec, Y3)
    return any(s.get(k) is not None for k in ("rev", "eps"))
