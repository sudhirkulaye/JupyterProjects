import sys,pickle,math,bisect,datetime as dt,collections
sys.path.insert(0, r"C:\MyDocuments\03Business\02workspace\JupyterProjects\split_bonus")
import config, nse
data=pickle.load(open("nse.pkl","rb"))
evs=nse.events(nse.load_cache())
res=[]
for e in evs:
    t=e["symbol"]; rows=data.get(t)
    if not rows: continue
    d=dt.date.fromisoformat(e["ex_date"])
    if d>dt.date.today(): continue
    ds=[r[0] for r in rows]; i=bisect.bisect_left(ds,d)
    if i==0 or i>=len(rows): continue
    D,P=rows[i],rows[i-1]
    if (D[0]-d).days>7 or D[4]<=0 or P[4]<=0: continue
    j=D[4]/P[4]; m=float(e["mult"])
    # NSE text may read either way: pick candidate closest to the jump
    cands=e.get("cands") or [(e["mult"],e["note"])]
    lt=[c for c in cands if float(c[0])<1] or cands
    best=min(lt,key=lambda c:abs(math.log(j/float(c[0]))))
    mm=float(best[0])
    st="unadjusted" if abs(math.log(j/mm))<abs(math.log(j)) else "adjusted"
    res.append(dict(sym=t,ex=D[0],P=P[0],note=best[1],mult=best[0],jump=j,state=st,cP=P[4],cD=D[4],gap=(D[0]-P[0]).days))
pickle.dump(res,open("events.pkl","wb"))
c=collections.Counter(r["state"] for r in res); print(c)
for r in res:
    if r["state"]=="unadjusted": print(r["sym"],r["ex"],r["note"],round(r["jump"],3),"gapdays",r["gap"])
