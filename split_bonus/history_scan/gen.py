import sys,pickle,math,re,collections,fractions,datetime as dt
sys.path.insert(0, r"C:\MyDocuments\03Business\02workspace\JupyterProjects\split_bonus")
import config, dbstate, sqlgen
data=pickle.load(open("nse.pkl","rb")); evs=pickle.load(open("events.pkl","rb")); cls=pickle.load(open("cls.pkl","rb"))
fixes,rej=pickle.load(open("rowfix.pkl","rb"))
cur=dbstate.connect().cursor(); uni=dbstate.universe(cur)
q=lambda v:"'"+str(v).replace("'","''")+"'"
F=lambda m:f"{m.numerator} / {m.denominator}"
stmts=[]; rep_rows=[]; rep_ev=[]; check_rows=[]
# 1. rows at the wrong level
for t,rr,f,L,b,a in fixes:
    m=fractions.Fraction(f).limit_denominator(100)
    for r in rr:
        d,o,h,l,c,last=r[0],r[1],r[2],r[3],r[4],r[5]
        cols=[]
        for col in ("low_price","high_price","open_price","last_price"):
            cols.append(f"{col} = IF({col} > 0 AND ABS(LN({col} / close_price)) < 0.2, {col} * {F(m)}, {col})")
        cols.append(f"close_price = close_price * {F(m)}")
        stmts.append(f"UPDATE nse_price_history SET {', '.join(cols)} WHERE nse_ticker = {q(t)} AND date = '{d}' AND close_price = {c:.3f};")
        rep_rows.append((t,d,c,c*float(m),f"row at the wrong price level x{float(m):.4g} (neighbours and NSE previous close agree)"))
# 2. events never adjusted
ETF=re.compile(r"ETF|BEES|GOLD|SILV|NIFTY|SENSEX|ADD$|IETF|MOM|LOWVOL|MID150|NV20|^CONS$|PSUBANK|MON100|QNIFTY|QGOLD|NIF|N50|BANKN|ICICI500|ICICITECH|IVZIN|LICMF|KOTAKGOLD|MIDCAP|GROWW")
todo=[]
for e in evs:
    if e["state"]!="unadjusted": continue
    m=e["mult"]; j=e["jump"]
    if e["gap"]>7 or e["cP"]<1: check_rows.append((e["sym"],e["ex"],e["note"],f"gap {e['gap']} days or price below Rs 1")); continue
    if abs(math.log(j/float(m)))>=0.2: check_rows.append((e["sym"],e["ex"],e["note"],f"jump x{j:.3f} vs ratio x{float(m):.3f}: ex-day move over 20%")); continue
    todo.append(dict(sym=e["sym"],ex=e["ex"],P=e["P"],m=fractions.Fraction(m),note=e["note"],why="NSE "+e["note"]))
for r in cls:
    if r["cat"]!="unexplained": continue
    j=r["jump"]; t=r["sym"]
    if ETF.search(t) and "-RE" not in t:
        for m in (fractions.Fraction(1,10),fractions.Fraction(1,100),fractions.Fraction(1,5),fractions.Fraction(1,50)):
            if abs(math.log(j/float(m)))<0.03:
                todo.append(dict(sym=t,ex=r["date"],P=r["prevdate"],m=m,note=f"ETF unit split 1:{m.denominator}",why=f"ETF unit split 1:{m.denominator} (no NSE corporate-action record; jump x{j:.4f})")); break
    if t=="CAPLIPOINT" and r["date"]==dt.date(2016,10,19):
        todo.append(dict(sym=t,ex=r["date"],P=r["prevdate"],m=fractions.Fraction(1,5),note="Stock Split Rs 10 to Rs 2",why="split Rs 10 -> Rs 2 (not in NSE's list; jump x0.201)"))
for i,ev in enumerate(sorted(todo,key=lambda x:(x["ex"],x["sym"])),1):
    s,D,P,m=ev["sym"],ev["ex"],ev["P"],ev["m"]; f=F(m)
    rows=data[s]; cP=[r for r in rows if r[0]==P][0][4]; cD=[r for r in rows if r[0]==D][0][4]
    blk=[f"-- [{i}] {s}  {ev['why']}  ex {D}  closes before it x {f}"]
    blk.append(f"SET @a := (SELECT d.close_price / p.close_price / ({f}) FROM nse_price_history p, nse_price_history d WHERE p.nse_ticker = {q(s)} AND p.date = '{P}' AND d.nse_ticker = {q(s)} AND d.date = '{D}');")
    blk.append(f"SET @go := IF(@a > 0 AND ABS(LN(@a)) < ABS(LN(@a) + LN({f})), 1, 0);")
    tk,t5=uni.get(s,(None,None))
    if t5:
        blk.append(f"UPDATE daily_data_s a JOIN nse_price_history n ON n.nse_ticker = {q(s)} AND n.date = a.date SET a.cmp = a.cmp * {f} WHERE a.name = {q(t5)} AND a.date < '{D}' AND a.cmp > 0 AND n.close_price > 0 AND {sqlgen.row_test('a.cmp / n.close_price', m)};")
    if tk:
        near=f"(SELECT n.close_price FROM nse_price_history n WHERE n.nse_ticker = {q(s)} AND n.date <= r.date ORDER BY n.date DESC LIMIT 1)"
        blk.append(f"UPDATE stock_analyst_reco r SET r.cmp = r.cmp * {f}, r.target = r.target * {f} WHERE r.ticker = {q(tk)} AND r.date < '{D}' AND r.cmp > 0 AND {sqlgen.row_test('r.cmp / ' + near, m)};")
    blk.append(f"UPDATE nse_price_history SET close_price = close_price * {f}, open_price = open_price * {f}, high_price = high_price * {f}, low_price = low_price * {f}, last_price = last_price * {f} WHERE nse_ticker = {q(s)} AND date < '{D}' AND @go = 1;")
    blk.append(f"INSERT IGNORE INTO stock_split_probability (ticker, date, close_price, previous_close_price, day_percent_change, is_processed, note) VALUES ({q(s)}, '{D}', {cD:.3f}, {cP:.3f}, {cD/cP-1:.4f}, 'NO', '');")
    blk.append(f"UPDATE stock_split_probability SET is_processed = 'YES', note = {q(ev['note'][:50])} WHERE ticker = {q(s)} AND date = '{D}' AND is_processed <> 'YES';")
    stmts.append("\n".join(blk))
    rep_ev.append((s,P,cP,cP*float(m),ev["why"]+f"; all {sum(1 for r in rows if r[0]<D)} closes before {D} x{float(m):.4g}"))
pickle.dump(dict(stmts=stmts,rep_rows=rep_rows,rep_ev=rep_ev,check=check_rows,todo=todo),open("gen.pkl","wb"))
print(len(rep_rows),"rows,",len(rep_ev),"events,",len(check_rows),"events to check")
