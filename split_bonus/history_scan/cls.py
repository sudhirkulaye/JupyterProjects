import sys,pickle,math,bisect,datetime as dt,collections
sys.path.insert(0, r"C:\MyDocuments\03Business\02workspace\JupyterProjects\split_bonus")
import config, nse, dbstate
data=pickle.load(open("nse.pkl","rb")); evs=pickle.load(open("events.pkl","rb"))
oth=nse.other_actions(nse.load_cache())
evidx=collections.defaultdict(list)
for e in evs: evidx[e["sym"]].append(e)
LO,HI=math.log(0.68),math.log(1.45)
CLEAN=sorted(set([a*b for a in [1,1/2,1/3,2/3,1/4,3/4,1/5,4/5,1/10,2/5,3/5,5/6,1/6,10/11,1/1.5] for b in [1,1/2,1/5,1/10,2/3]]))
def snapc(x):
    b=min(CLEAN,key=lambda c:abs(math.log(x/c))); return b if abs(math.log(x/b))<0.06 else None
out=[]
for t,rows in data.items():
    i=1
    while i<len(rows):
        c0,c=rows[i-1][4],rows[i][4]
        if c0<=0 or c<=0: i+=1; continue
        j=math.log(c/c0)
        if LO<j<HI: i+=1; continue
        d=rows[i][0]; gap=(d-rows[i-1][0]).days
        rec=dict(sym=t,date=d,prevdate=rows[i-1][0],c0=c0,c=c,jump=math.exp(j),gap=gap,i=i)
        # spike: within next 3 rows the level comes back
        back=None
        for k in range(i+1,min(i+4,len(rows))):
            if rows[k][4]>0 and abs(math.log(rows[k][4]/c0))<0.2: back=k; break
        ev=[e for e in evidx.get(t,[]) if abs((e["ex"]-d).days)<=7]
        dm=[s for ex,s in oth.get(t,[]) if abs((dt.date.fromisoformat(ex)-d).days)<=10]
        if back is not None: rec["cat"]="spike"; rec["back"]=back
        elif ev: rec["cat"]="nse event "+ev[0]["state"]; rec["ev"]=ev[0]
        elif dm: rec["cat"]="demerger/other NSE action"; rec["nse"]="; ".join(dm)
        elif gap>20: rec["cat"]="data gap"
        else:
            rec["cat"]="unexplained"; rec["snap"]=snapc(math.exp(j))
        out.append(rec); i = back + 1 if back is not None else i + 1
pickle.dump(out,open("cls.pkl","wb"))
print(collections.Counter(r["cat"] for r in out))
