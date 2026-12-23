"""Exact reversal-only certificates on the 25 visible orders of Table B1."""
from pathlib import Path
import csv,json
from fractions import Fraction
from itertools import combinations
from collections import defaultdict
D=Path(__file__).resolve().parent
def clique_cover(V,E,k):
    groups=[[] for i in range(k)]
    def search(i):
        if i==len(V):return True
        a=V[i]
        for g in groups:
            if all(tuple(sorted((a,b))) in E for b in g):
                g.append(a)
                if search(i+1):return True
                g.pop()
                if not g:break
        return False
    if search(0):return [g[:] for g in groups]
def prove(rows):
    # Entries are ranks; enumerate all distinct ways to raise a subset by one.
    sums=list(map(sum,rows))
    qualified=[(i,j) for i,u in enumerate(sums) for j,v in enumerate(sums) if v-u>=2]
    options=[sorted(set(tuple(int(x>k) for x in col) for k in range(26))) for col in zip(*rows)]
    def gap(p):return sums[p[1]]-sums[p[0]]
    def lower(p):
        i,j=p
        return gap(p)+sum(min(u[j]-u[i] for u in opt) for opt in options)
    risky=[p for p in qualified if lower(p)<0]
    tie_only=[p for p in qualified if lower(p)==0]
    def conflict(p,q):
        i,j=p
        a,b=q
        possible={(gap(p),gap(q)):[]}
        for opt in options:
            steps={(u[j]-u[i],u[b]-u[a]):sum(x==0 for x in u) for u in opt}
            possible={(x+r,y+s):path+[cut] for (x,y),path in possible.items() for (r,s),cut in steps.items()}
        for (x,y),path in possible.items():
            if max(x,y)<0:
                # Direct score replay of the seven cuts. Equal ranks cannot straddle a cut.
                sr=[sum(r+(r>k) for r,k in zip(row,path)) for row in rows]
                assert sr[j]-sr[i]==x and sr[b]-sr[a]==y
                return path
    E={}
    for a,b in combinations(range(len(risky)),2):
        path=conflict(risky[a],risky[b])
        if path is not None:E[a,b]=path
    V=range(len(risky))
    for k in reversed(range(len(risky)+1)):
        C=next((s for s in combinations(V,k) if all(e not in E for e in combinations(s,2))),None)
        if C is not None:break
    cover=clique_cover(list(V),E,k)
    assert cover and len(cover)==len(C) and sorted(sum(cover,[]))==list(V)
    valid={p for p in qualified if lower(p)>=0}
    return dict(eligible=len(qualified),safe=len(valid),one=len(valid)+len(C),separate=len(valid)+1,
                n_edges=len(E),tie_only=tie_only,risky=risky,partition=cover,independent=C,
                witnesses=[[a,b,path] for (a,b),path in E.items()])
if __name__=='__main__':
    with (D/'lingshu_cell_arxiv_v1_table_b1_26.csv').open(encoding='utf-8-sig') as f:
        data=list(csv.DictReader(f))
    metrics=['DES','PDS','MAE','spearman_deg','spearman_lfc','AUPRC','pearson_delta']
    nums=[[Fraction(r[m])*(1 if m=='MAE' else -1) for m in metrics] for r in data[1:]]
    ranks=[[1+sum(c[i]<v for c in nums) for i,v in enumerate(row)] for row in nums]
    res=prove(ranks)
    res['names']=[r['team'] for r in data[1:]]
    print({k:v for k,v in res.items() if k not in ('names','witnesses')})
    (D/'strict.json').write_text(json.dumps(res,indent=1)+'\n')
