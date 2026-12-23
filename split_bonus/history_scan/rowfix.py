import pickle,math,collections,bisect
data=pickle.load(open("nse.pkl","rb")); evs=pickle.load(open("events.pkl","rb")); cls=pickle.load(open("cls.pkl","rb"))
evby=collections.defaultdict(list)
for e in evs: evby[e["sym"]].append((e["ex"],float(e["mult"])))
cand={r["sym"] for r in cls}
BASE=[1/2,1/3,2/3,1/4,3/4,1/5,4/5,2/5,3/5,1/6,5/6,10/11,1/10]
SIMPLE=sorted(set([a*b for a in BASE+[1] for b in [1,1/2,1/5,1/10,2,5,10,3/2,3,4]]))
def snaps(x,tol=0.04):
    b=min(SIMPLE,key=lambda c:abs(math.log(x/c))); return b if abs(math.log(x/b))<tol else None
fixes=[]; rejected=[]
for t in sorted(cand):
    rows=data[t]; n=len(rows); ev=sorted(evby.get(t,[]))
    def fcum(d):
        f=1.0
        for ex,m in ev:
            if ex>d: f*=m
        return f
    k=[None]*n
    for i in range(n-1):
        c,pv=rows[i][4],rows[i+1][6]
        if c>0 and pv>0 and (rows[i+1][0]-rows[i][0]).days<=7: k[i]=c/pv
    mis=[None]*n
    for i in range(n):
        if k[i] is None: continue
        r=fcum(rows[i][0])/k[i]
        mis[i]= r if abs(math.log(r))>0.25 else 1.0
    i=0
    while i<n:
        if mis[i] is None or mis[i]==1.0: i+=1; continue
        j=i
        while j+1<n and mis[j+1] not in (None,1.0): j+=1
        run=list(range(i,j+1)); L=len(run)
        before= i>0 and mis[i-1]==1.0
        after= j+1<n and mis[j+1]==1.0
        fs=[snaps(mis[x]) for x in run]
        ok = L<=60 and before and after and all(fs) and len(set(round(f,6) for f in fs))==1 and rows[i][4]>=1 and "-RE" not in t
        (fixes if ok else rejected).append((t,[rows[x] for x in run],fs[0] if fs and fs[0] else None,L, before, after))
        i=j+1
pickle.dump((fixes,rejected),open("rowfix.pkl","wb"))
print("fix runs",len(fixes),"rows",sum(f[3] for f in fixes),"| rejected runs",len(rejected),"rows",sum(r[3] for r in rejected))
print(collections.Counter(f[3] for f in fixes).most_common(8))
for t,rr,F,L,b,a in fixes:
    if t in ("DIXON","EICHERMOT","FINPIPE","IRCON","REDINGTON","AARTIIND","VBL") or L>3: print(t,rr[0][0],rr[-1][0],L,round(F,4))
