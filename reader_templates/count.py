"""Exact count of safe and unsafe maximum independent sets for each trial."""
from argparse import ArgumentParser
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from fractions import Fraction
from collections import Counter
import csv,json

def opt(n,edges):
    a=[0]*n
    for i,j in edges:
        a[i]|=1<<j
        a[j]|=1<<i
    @lru_cache(maxsize=500000)
    def f(G):
        if not G: return (0,1)
        # Split into connected components, starting with a minimum-label vertex.
        C=Q=G&-G
        while Q:
            v=Q&-Q
            Q^=v
            new=(a[v.bit_length()-1]&G)&~C
            C|=new; Q|=new
        if C!=G:
            i,u=f(C);j,v=f(G^C)
            return i+j,u*v
        # A maximum independent set must intersect every closed neighbourhood.
        # Branch on the first selected vertex there, in increasing label order.
        H=G
        d=n+1
        while H:
            v=H&-H
            H^=v
            N=G&a[v.bit_length()-1]
            if N.bit_count()<d:
                d=N.bit_count();K=N|v
        best=cnt=0
        while K:
            v=K&-K;K^=v;G^=v
            i,b=f(G&~a[v.bit_length()-1])
            if i+1>best:best,cnt=i+1,b
            elif i+1==best:cnt+=b
        return best,cnt
    answer=f((1<<n)-1)
    f.cache_clear()
    return answer

def exact_counts(d,work):
    with (d/'held.csv').open() as fh: rows=list(csv.DictReader(fh))
    index=Counter(); items=[]
    for row in rows:
        t=row['view']
        i=index[t];index[t]+=1
        doc=json.loads((d/f"{t}_{i}.json").read_text())
        for key in ('fixed','exception'):
            n=int(row['eligible']); edges=doc[key]['edges']
            l,A=opt(n,edges)
            expected=int(row[key+'_length'])
            if l!=expected:raise ValueError((l,expected))
            u,B=opt(n,edges+doc['actual']) if doc['actual'] else (l,A)
            safe=B if u==l else 0
            if u>l or not (0<=safe<=A):raise ValueError((u,safe))
            items.append(dict(view=t,entrant=row['entrant'],policy=key,length=l,optimal=A,exposed=A-safe))
    if len(items)!=284:raise ValueError(len(items))
    with (work/'frequencies.csv').open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(items[0]))
        writer.writeheader();writer.writerows(items)
    for k in ('fixed','exception'):
        q=[w for w in items if w['policy']==k]
        F=[Fraction(w['exposed'],w['optimal']) for w in q]
        print(k,'some',sum(x>0 for x in F),'all',sum(x==1 for x in F),'sum',float(sum(F)),
              'max',max(F),'largest number of optima',max(w['optimal'] for w in q),flush=True)
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--graphs',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    o=p.parse_args();o.work.mkdir(exist_ok=True,parents=True)
    exact_counts(o.graphs,o.work)

