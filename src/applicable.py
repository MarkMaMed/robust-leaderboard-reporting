"""Per-reader coverage on finite ranking tables. No samples or numerical integration."""
from fractions import Fraction as Fr
from functools import lru_cache
from itertools import permutations, combinations
from math import comb, lcm
import json
from pathlib import Path
import numpy as np
import pandas as pd
from core import domain
from one_correction import maskset
def volume(values):
    knots=sorted(map(int,values))
    if knots[0]>=0: return Fr(1)
    if knots[-1]<=0: return Fr(0)
    d=len(knots)-1
    v=[Fr(max(x,0)**d) for x in knots]
    for order in range(1,d+1):
        v=[(v[i+1]-v[i])/(b-a) if a!=b else Fr(comb(d,order)*max(a,0)**(d-order) if a>0 else 0)
            for i,(a,b) in enumerate(zip(knots,knots[order:]))]
    assert 0<=v[0]<=1
    return v[0]

def opt(n,edges,vals):
    # exact maximum-weight independent set, then longest among equal-weight solutions
    mult=lcm(*(x.denominator for x in vals));w=[int(v*mult)*(n+1)+1 for v in vals]
    adj=[0]*n
    for i,j in edges:adj[i]|=1<<j;adj[j]|=1<<i
    @lru_cache(maxsize=150000)
    def solve(S):
        if S==0:return 0,0
        if calls[0]>5000000:raise ValueError('memory budget')
        calls[0]+=1
        v=-1;deg=-1
        for i in maskset(S):
            B=1<<i;N=adj[i]&S
            if not N:
                a,b=solve(S^B);return a+w[i],b|B
            if N.bit_count()>deg:v=i;deg=N.bit_count()
            for j in maskset(N):
                if w[i]>=w[j] and (N&~((1<<j)|adj[j]))==0:
                    return solve(S^(1<<j))
        # Connected components are independent.
        comp=front=S&-S
        while front:
            i=(front&-front).bit_length()-1
            add=adj[i]&S&~comp
            front=(front^(1<<i))|add;comp|=add
        if comp!=S:
            a,b=solve(comp);c,d=solve(S^comp);return a+c,b|d
        T=S^(1<<v)
        a,b=solve(T&~adj[v])
        return max((a+w[v],b|(1<<v)),solve(T))
    calls=[0]
    value,pick=solve((1<<n)-1)
    assert value==sum(w[i] for i in maskset(pick))
    assert not any(pick&(1<<i) and pick&(1<<j) for i,j in edges)
    solve.cache_clear()
    return set(maskset(pick)),calls[0]

def analyze(obj):
    tag=obj['tag'];space=obj['space']
    meta=json.load(open('results/'+tag+'.json'));C=np.load('results/'+tag+'.npz')['C']
    n=meta['summary']['n'];names=meta['names'];g=len(C);W=domain(g,space)
    score=C.sum(2)
    regions={};equal=set()
    for i,j in permutations(range(len(names)),2):
        gaps=4*W@(score[:,j]-score[:,i])-int(n)*W.sum(1)
        if max(gaps)<0:continue
        p=names[i],names[j]
        regions[p]=volume(gaps)
        if sum(gaps)>=0:equal.add(p)
        if max(gaps)>min(gaps):assert volume(gaps)+volume(-gaps)==1
    directions=list(map(tuple,obj['directions']))
    safe=set(regions)-set(directions)
    selected=set(regions)-set(map(tuple,obj['exclude']))
    edges=[(i,j) for i,j,*_ in obj['shared_edges']]
    data=[regions[d] for d in directions]
    picks={}; info={}
    for key,weights in [('applicability',data),('equal',[Fr(d in equal) for d in directions]),('count_tiebreak',[len(directions)+1+v for v in data])]:
        X,calls=opt(len(directions),edges,weights);picks[key]=safe|{directions[i] for i in X};info[key]=calls
    def calc(A):
        v=sum((regions[d] for d in A),Fr(0));pairs={tuple(sorted(p)) for p in A}; E=A&equal
        # Expected surviving statements conditional on neither endpoint being withdrawn
        # are reported separately from the minimum expectation over one common set.
        least=min(sum((regions[p] for p in A if not set(p)&set(D)),Fr(0)) for D in combinations(names,2))
        return dict(size=len(A),unordered=len(pairs),both=len(A)-len(pairs),equal=len(E),mass=float(v),exact=str(v),min_live=float(least))
    res={k:calc(A) for k,A in dict(eligible=set(regions),safe=safe,selected=selected,**picks).items()}
    assert res['selected']['size']==res['count_tiebreak']['size']
    assert res['applicability']['mass']>=res['count_tiebreak']['mass']>=res['selected']['mass']
    return dict(tag=tag,space=space,details=res,calls=info,claims={d:sorted(v) for d,v in picks.items()},
                probabilities=[[a,b,str(regions[a,b])] for a,b in sorted(regions)])

if __name__=='__main__':
    assert volume([0]*4)==1 and volume([0,-1,0])==0
    assert volume([-1,-1,1,1])==Fr(1,2)
    for g in (2,3,4,6):
        for k in range(5):assert volume([4-k]+[-k]*(g-1))==Fr(4-k,4)**(g-1)
    items=[];rows=[]
    for o in json.load(open('results/one_correction.json')):
        t=analyze(o);items.append(t)
        print(t['tag'],t['space'],t['calls'],flush=True)
        rows.extend(dict(tag=t['tag'],space=t['space'],policy=k,**v) for k,v in t['details'].items())
    Path('results/applicable.json').write_text(json.dumps(items))
    df=pd.DataFrame(rows)
    df.to_csv('results/applicable.csv',index=False)
    print(df.groupby(['space','policy']).sum(numeric_only=True).to_string())
