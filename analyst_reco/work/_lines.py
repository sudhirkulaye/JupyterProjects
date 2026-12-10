import sys; sys.path.insert(0, ".")
import glob,re,sys
from pdftext import pages
B=r'C:/MyDocuments/03Business/05ResearchAndAnalysis/StockInvestments/ResearchReports/CompanyResearchReports/'
labs=sys.argv[2].split(',')
for f in sys.argv[1].split(','):
    print('==',f)
    seen=set()
    for i,pg in enumerate(pages(glob.glob(B+'*/*/'+f+'.pdf')[0])):
        for ln in pg.splitlines():
            ln=ln.strip()
            if any(ln.lower().startswith(l.lower()) for l in labs) and len(re.findall(r'\d+',ln))>=3 and ln not in seen:
                seen.add(ln); print(f'  p{i+1}',ln[:150])
