"""How much does fractional placement enlarge the exact graph?
From replay-full run python3 ../entrant/fraction.py. Only reads frozen evidence.
"""
import json,gzip,csv,sys
from pathlib import Path
from itertools import combinations
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'src'))
from core import matrix
from data import wei
from joint import clip
from run import form, generating_simplex, eligible_poly, two_halfspaces, profile, frontier
def count(rec,ranks,extra):
    n,g,m=ranks.shape
    space=rec["space"]
    pairs=np.asarray(rec["pairs"])
    a,b=pairs.T
    C=matrix(ranks)
    contribution=(C[:,b,:]-C[:,a,:]).transpose(1,2,0)
    original=contribution.sum(axis=1)
    full=[form(4*total-n,space) for total in original]
    adverse=-(ranks[:,:,b]<ranks[:,:,a]).sum(axis=0).T
    simplex=generating_simplex(g)
    base=[eligible_poly(simplex,f,g) for f in full]
    for policy in ('addition','both'):
        new=[]
        # Every fractional edge is also an independent-placement edge.
        for p,q,*_ in extra[policy]:
            lp=eligible_poly(base[p],full[q],g+1)
            codes=profile(ranks,pairs[p],pairs[q])
            total=np.array([sum(frontier(codes[:,j])[0]) for j in range(g)])
            for d in range(-1,m if policy=='both' else 0):
                if d in pairs[p] or d in pairs[q]:continue
                x,y=[original[i] if d==-1 else original[i]-contribution[i,d] for i in (p,q)]
                region=two_halfspaces(lp,x+adverse[p],y+adverse[q],g,space)
                if region and clip(region,form(-x-y-total,space),1<<(g+4)):
                    new.append((p,q))
                    break
        lst=set(rec["results"][policy]["chosen"])
        assert not any(i in lst and j in lst for i,j in new)
        yield dict(tag=rec["tag"],space=space,policy=policy,separate_extra=len(extra[policy]),
                   fractional_extra=len(new),exact=rec["results"][policy]["edges"])
def main():
    with gzip.open(D/'relaxed_only_edges.json.gz','rt') as f:delta=json.load(f)
    rows=[]
    for tag,ranks,*_ in wei():
        for space in ('simplex','near'):
            with gzip.open(D/f'{tag}.{space}.json.gz','rt') as f:rec=json.load(f)
            rows.extend(count(rec,ranks,delta[f"{tag}.{space}"]))
    assert len(rows)==48
    with (D/'fraction.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for space in ('simplex','near'):
        for mode in ('addition','both'):
            print(space,mode,{k:sum(z[k] for z in rows if z['space']==space and z['policy']==mode) for k in ('separate_extra','fractional_extra','exact')})
if __name__=='__main__':main()
