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

def example():
    cases='badc badc dcba dcba abcd cdab acbd cadb'.split()
    val=lambda word,j:sum(w.index(word[1])-w.index(word[0]) for w in cases[:j])
    ok={a+b for a,b in permutations('abcd',2) if val(a+b,8)>=2}
    assert ok=={'ab','ad','cb','cd'} and all(val(t,8)==2 for t in ok)
    def drop(t,w,pos):
        return int(w.index(t[1])<pos)-int(w.index(t[0])<pos)
    for a,b in combinations(sorted(ok),2):
        z={(0,0)}
        for w in cases:
            z={(i+drop(a,w,k),j+drop(b,w,k)) for i,j in z for k in range(5)}
        if a=='ab' and b=='cd':
            assert max(u+v for u,v in z)==4 and {(4,0),(0,4)}<=z
        elif a=='ad' and b=='cb':
            assert {(3,1),(1,3)}<=z
        else:
            assert any(u>=3 and v>=3 for u,v in z)
    print('Eight-case strict example verified')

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
        cost+=w
        for i in G:
            a,b=P[i]
            assert d not in (a,b)
            h=q[i]
            change=lambda t,x:t[b][x]-t[a][x] if x!=-1 else 0
            z=[v-change(t,d)+change(t,x) for t,v,x in zip(C,old[i],X)]
            assert (any(x>=0 and y<=0 for x,y in zip(h,z)) or
                    any(h[l]>0>h[j] and h[l]*z[j]-h[j]*z[l]<=0 for l,j in permutations(range(g),2)))
            cover[i]+=w
    residual=sum(max(0,den-cover[i]) for i in range(len(P)))
    bound=[(k*cost+residual)//den for k in (2,3)]
    assert bound[0]==doc['bound']
    with gzip.open(B/'reader_coverage/reader-graphs'/f'{tag}.simplex.both.json.gz') as f:
        graph=json.load(f)
    assert P==list(map(tuple,graph['pairs']))
    adj=[set() for _ in P]
    for u,v,*_ in graph['union']:
        adj[u].add(v);adj[v].add(u)
    x=graph['union_list']
    assert len(set(x))==len(x) and all(v not in adj[u] for u,v in combinations(x,2))
    unused=set(range(len(P)))-set(x)
    lower=[];L=len(x)
    for _ in range(2):
        live=unused.copy(); chosen=[]
        while live:
            v=min(live,key=lambda i:(len(adj[i]&live),i))
            chosen.append(v);unused.remove(v)
            live-={v}|adj[v]
        assert all(v not in adj[u] for u,v in combinations(chosen,2))
        L+=len(chosen);lower.append(L)
    return [tag,len(P),len(doc['groups']),lower[0],bound[0],lower[1],bound[1]]

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    inputs=Path(sys.argv[1])
    example()
    sources=json.loads(Path('reader_coverage/sources.json').read_bytes())
    data=json.loads(Path('menus/two_budget.json').read_bytes())
    assert sorted(d['view'] for d in data)==sorted(p.stem for p in Path('results').glob('*_[0-9]*.npz'))
    out=[audit(s,sources) for s in data]
    print('view,eligible,groups,k2_lower,k2_upper,k3_lower,k3_upper')
    for row in out:print(','.join(map(str,row)))
    print('total,'+','.join(str(sum(c)) for c in list(zip(*out))[1:]))

