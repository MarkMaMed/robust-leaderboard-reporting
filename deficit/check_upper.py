"""Exact arithmetic check of reported list-size bounds. No optimizer required."""
import json,gzip,csv,hashlib
from pathlib import Path
from itertools import permutations,combinations
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
import sys

B=Path.cwd()
sys.path.insert(0,str(B))
from menus.independent import raw_counts
import numpy as np

def audit(doc,sources):
    tag=doc['view']
    label,size=tag.rsplit('_',1)
    file=f'{label}_performance_top{size}.csv'
    meta=json.loads((B/'results'/f'{tag}.json').read_bytes())
    n=meta['summary']['n']
    cols=meta['criteria']
    C=raw_counts(inputs/file,sources['inputs/'+file]['sha256'],meta['names'],cols,n,
                 {'CPA'} if tag.startswith('genetic') else set()).sum(axis=0)
    g,m,_=C.shape
    C=C.tolist()
    P=[];q=[];old=[]
    for a,b in permutations(range(m),2):
        v=[sum(t[b])-sum(t[a]) for t in C]
        if 4*max(v)<n:continue
        P.append((a,b))
        q.append([4*j-n for j in v]);old.append(v)
    assert len(P)==doc['eligible']
    den=doc['den']
    assert type(den)==int and den>0
    cover=Counter();cost=0
    for d,X,G,w in doc['groups']:
        assert type(w)==int and w>0
        assert type(d)==int and -1<=d<m and len(X)==g and all(type(v)==int and 0<=v<m for v in X)
        assert len(G)==len(set(G)) and all(type(i)==int and 0<=i<len(P) for i in G)
        if len(sys.argv)>3 and sys.argv[3]=='fixed':
            assert len(set(X))==1 and d!=X[0]
        cost+=w
        for i in G:
            a,b=P[i]
            assert d not in (a,b)
            h=q[i]
            change=lambda t,x:t[b][x]-t[a][x] if x!=-1 else 0
            z=[v-change(t,d)+change(t,x) for t,v,x in zip(C,old[i],X)]
            z=[20*t+n for t in z]
            assert (any(x>=0 and y<=0 for x,y in zip(h,z)) or
                    any(h[l]>0>h[j] and h[l]*z[j]-h[j]*z[l]<=0 for l,j in permutations(range(g),2)))
            cover[i]+=w
    residual=sum(max(0,den-cover[i]) for i in range(len(P)))
    bound=[(k*cost+residual)//den for k in (2,3)]
    assert bound[1]==doc['bound']
    return [tag,len(P),len(doc['groups']),bound[0],bound[1]]

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    inputs=Path(sys.argv[1])
    sources=json.loads(Path('reader_coverage/sources.json').read_bytes())
    data=json.loads(Path(sys.argv[2]).read_bytes())
    assert sorted(d['view'] for d in data)==sorted(p.stem for p in Path('results').glob('*_[0-9]*.npz'))
    out=[audit(s,sources) for s in data]
    print('view,eligible,groups,k2_upper,k3_upper')
    for row in out:print(','.join(map(str,row)))
    print('total,'+','.join(str(sum(c)) for c in list(zip(*out))[1:]))

