"""Compact builder for lender specs. Percent values are given in % and stored as fractions."""
Q=['FY24Q3','FY24Q4','FY25Q1','FY25Q2','FY25Q3','FY25Q4','FY26Q1','FY26Q2','FY26Q3','FY26Q4','FY27Q1','FY27Q2']
ROW=dict(nim=15,nii=12,oth=17,tot=18,ppp=20,prov=22,pbt=24,tax=26,pat=27,dep=57,loan=59,disb=62,slip=64,slipp=65,gnpa=66,nnpa=67,gp=68,np=69,pcr=71,cost=72,casa=73,car=74,roa=76,roe=77,br=79,atm=80,emp=81,
 retail=93,home=94,lap=95,auto=96,gold=97,osec=98,pl=99,card=100,ounsec=101,agri=102,corp=103,cv=104,mfi=105,sme=106,ecorp=107,whole=108,onr=109,total=110)
PCT={'nim','slipp','gp','np','pcr','cost','casa','car','roa','roe'}
FLOW=('nii','oth','tot','ppp','prov','pbt','tax','pat','disb','slip')
STOCK=('dep','loan','gnpa','nnpa','gp','np','casa','car','br','atm','emp','retail','home','lap','auto','gold','osec','pl','card','ounsec','agri','corp','cv','mfi','sme','ecorp','whole','onr','total')
ORDER=list(ROW)
def spec(t,src,q,a,names=None,auto=True,scale=1):
    """q: {key: [12 values aligned to Q] or {period: value}}; a: {key: {year: value}}; names: {key: (own name, note)}"""
    log=[]; q={k:({p:v for p,v in zip(Q[-len(x):],x) if v is not None} if isinstance(x,list) else dict(x)) for k,x in q.items()}
    a={k:dict(x) for k,x in a.items()}
    if scale!=1:
        for d in(q,a):
            for k in d:
                if k not in PCT and k not in('br','atm','emp'): d[k]={p:round(v*scale,2) for p,v in d[k].items()}
    for y in('FY24','FY25','FY26'):
        for k in FLOW:
            z=[q.get(k,{}).get(f'{y}Q{i}') for i in range(1,5)]
            if None not in z:
                s=round(sum(z),1); o=a.setdefault(k,{}).get(y)
                if o is None: a[k][y]=s
                elif abs(o-s)>max(.01*abs(s),2): log.append(f'{t} {k} {y}: year {o} vs quarters {s}')
        for k in STOCK:
            z=q.get(k,{}).get(y+'Q4'); o=a.get(k,{}).get(y)
            if z is not None:
                if o is None: a.setdefault(k,{})[y]=z
                elif abs(o-z)>.01*abs(z)+.02: log.append(f'{t} {k} {y}: year {o} vs Q4 {z}')
    for d in(q,a):   # cost ratio
        for p in d.get('ppp',{}):
            if p in d.get('tot',{}) and d['tot'][p]: d.setdefault('cost',{}).setdefault(p,round(100*(1-d['ppp'][p]/d['tot'][p]),1))
    for n,d in(('q',q),('a',a)):
        g=lambda k,p:d.get(k,{}).get(p)
        for p in sorted({p for k in d for p in d[k]}):
            v=lambda *K:all(g(k,p) is not None for k in K)
            def chk(name,x,y,tol): 
                if abs(x-y)>tol: log.append(f'{t} {p} {name}: {round(x,1)} vs {round(y,1)}')
            if v('nii','oth','tot'): chk('NII+other=total',g('nii',p)+g('oth',p),g('tot',p),.006*g('tot',p)+1.5)
            if v('ppp','prov','pbt'): chk('PPP-prov=PBT',g('ppp',p)-g('prov',p),g('pbt',p),.006*abs(g('ppp',p))+1.5)
            if v('pbt','tax','pat'): chk('PBT-tax=PAT',g('pbt',p)-g('tax',p),g('pat',p),.006*abs(g('pbt',p))+1.5)
            if v('gnpa','loan','gp') and not .8<g('gnpa',p)/g('loan',p)*100/g('gp',p)<1.2: log.append(f'{t} {p} GNPA% {g("gp",p)} vs {round(g("gnpa",p)/g("loan",p)*100,2)}')
            if v('gp','np') and g('np',p)>g('gp',p): log.append(f'{t} {p} NNPA>GNPA')
            if v('total'):
                sub=sum(g(k,p) or 0 for k in('retail','agri','corp')); 
                if v('retail') : chk('mix=total',sub,g('total',p),.006*g('total',p)+2)
                r=[g(k,p) for k in('home','lap','auto','gold','osec','pl','card','ounsec') if g(k,p) is not None]
                if r and v('retail'): chk('retail lines',sum(r),g('retail',p),.006*g('retail',p)+2)
                r=[g(k,p) for k in('cv','mfi','sme','ecorp','whole','onr') if g(k,p) is not None]
                if r and v('corp'): chk('corporate lines',sum(r),g('corp',p),.006*g('corp',p)+2)
    rows=[]
    for k in ORDER:
        A,B=a.get(k,{}),q.get(k,{})
        if not A and not B: continue
        f=(lambda v:round(v/100,5)) if k in PCT else (lambda v:round(v,1))
        r=ROW[k]; it=dict(sheet='ModelBFSI',row=r,q_row=r+(128 if 57<=r<=81 else 127),a={p:f(v) for p,v in A.items()},q={p:f(v) for p,v in B.items()},fmt='pct' if k in PCT else 'int')
        if names and k in names: it['actual'],it['note']=names[k]
        rows.append(it)
    # correct the credit card share formula
    from openpyxl.utils import get_column_letter as L
    rows.append({"sheet":"ModelBFSI","cells":{f"{L(c)}245":f"=IFERROR({L(c)}227/{L(c)}$237, 0)" for c in range(10,22)}})
    return dict(quarter='FY27Q2',sources=src,rows=rows),log

def screener(t,folder='.'):
    """Yearly and quarterly standard lines from the Screener sheet of the same workbook."""
    import openpyxl
    w=openpyxl.load_workbook(f'{folder}/{t}_FY27Q2.xlsx',data_only=True)['Data Sheet']
    out={'a':{},'q':{}}; per=None; part=None
    for r in w.iter_rows(min_row=1,max_row=93,max_col=11,values_only=True):
        if r[0]=='Report Date':
            ds=[x for x in r[1:]]; part='q' if any(x and x.month not in(3,12) for x in ds) else 'a'
            per=[(f'FY{(x.year+(x.month>3))%100:02d}'+(f'Q{((x.month-4)%12)//3+1}' if part=='q' else '')) if x else None for x in ds]
        elif per and isinstance(r[0],str):
            out[part].setdefault(r[0].strip(),{}).update({p:v for p,v in zip(per,r[1:]) if p and isinstance(v,(int,float))})
    return out
def with_screener(t,q,a,nbfc=True,skip=(),folder='.'):
    """Fill missing total income (net of interest), PBT, tax, PAT and yearly borrowings; return check lines."""
    s=screener(t,folder); log=[]
    for part,d in(('q',q),('a',a)):
        S=s[part]; f=lambda n,p:S.get(n,{}).get(p)
        for p in S.get('Sales',{}):
            if p in skip: continue
            v={}
            if f('Interest',p) is not None:
                if nbfc: v['tot']=S['Sales'][p]+(f('Other Income',p) or 0)-f('Interest',p)
                v['pbt'],v['tax'],v['pat']=f('Profit before tax',p),f('Tax',p),f('Net profit',p)
            for k,x in v.items():
                if x is None: continue
                have=d.setdefault(k,{}).get(p)
                if have is None:
                    if nbfc: d[k][p]=round(x,1)
                elif abs(have-x)>max(.02*abs(x),3): log.append(f'{t} {p} {k}: {have} but Screener {round(x,1)}')
    if nbfc:
        for p,x in s['a'].get('Borrowings',{}).items():
            if p in skip: continue
            have=a.setdefault('dep',{}).get(p)
            if have is None: a['dep'][p]=round(x,1)
            elif abs(have-x)>.03*x: log.append(f'{t} {p} borrowings {have} but Screener {round(x,1)}')
    return log
