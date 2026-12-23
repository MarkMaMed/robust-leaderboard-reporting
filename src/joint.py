"""Exact depth of simultaneous failures for fixed withdrawal sets.
Double description in nonnegative, homogeneous weights. All integers are Python ints.
"""
from itertools import combinations, permutations
from math import gcd
from pathlib import Path
import pandas as pd,numpy as np,json,time
from core import matrix,domain
def clip(poly,h,bit):
    plus=[];minus=[];new=[]
    for v,A in poly:
        a=sum(x*y for x,y in zip(v,h))
        if a>0:
            plus.append((v,A,a));new.append((v,A))
        elif a<0:minus.append((v,A,a))
        else:new.append((v,A|bit))
    for v,A,a in plus:
        for w,B,b in minus:
            I=A&B
            if any((C&I)==I for _,C in poly if C!=A and C!=B):continue
            u=[a*y-b*x for x,y in zip(v,w)]
            d=gcd(*u)
            new.append((tuple(x//d for x in u),I|bit))
    return new

def depth(R,names,drop,space,tag,C=None):
    if space not in ('uniform','near','positive','simplex'):
        raise ValueError("Joint search accepts continuous weight simplices only")
    n,g,m=R.shape
    assert np.isfinite(R).all() and len(names)==m and len(set(names))==m
    assert len(set(drop))==len(drop) and all(0<=i<m for i in drop)
    if C is None:C=matrix(R)
    W=domain(g,space)
    surviving=[k for k in range(m) if k not in drop]
    F=W@C.sum(2)
    H=W@C[:,:,surviving].sum(2)
    q=len(W)
    basis=[(tuple(int(i==j) for j in range(q)),(2**q-1)^(1<<i)) for i in range(q)]
    fac=n*W.sum(1)
    K=[]
    for a,b in permutations(surviving,2):
        f=4*(F[:,b]-F[:,a])-fac
        h=H[:,a]-H[:,b]
        if max(f)<0 or max(h)<0:continue
        p=clip(clip(basis,f.tolist(),1<<q),h.tolist(),2<<q)
        if p:K.append((a,b,f.tolist(),h.tolist(),len(p)))
    K.sort(key=lambda x:x[-1])
    best=0;w=basis[0][0];steps=0
    def branch(P,candidates,level):
        nonlocal best,w,steps
        steps+=1
        if level>best:best=level;w=P[0][0]
        if level+len(candidates)<=best:return
        choices=[]
        bit=1<<(q+2*level)
        for i in candidates:
            a,b,f,h,_=K[i]
            Q=clip(P,f,bit)
            if Q:Q=clip(Q,h,bit<<1)
            if Q:choices.append((i,Q))
        if level+len(choices)<=best:return
        choices.sort(key=lambda x:len(x[1]))
        for j,(i,Q) in enumerate(choices):
            if level+len(choices)-j<=best:break
            branch(Q,[e for e,_ in choices[j+1:]],level+1)
    branch(basis,list(range(len(K))),0)
    weight=[sum(int(W[i,j])*w[i] for i in range(q)) for j in range(g)]
    d=gcd(*weight)
    weight=[x//d for x in weight]
    # Check the witness by reranking both rosters from scratch.
    def scores(S):
        T=R[:,:,S]
        z=(T[:,:,:,None]>T[:,:,None,:]).sum((0,3),dtype=np.int64).tolist()
        return {k:sum(weight[j]*z[j][i] for j in range(g)) for i,k in enumerate(S)}
    raw=scores(list(range(m)));live=scores(surviving)
    broken=[(names[i],names[j]) for i,j in permutations(surviving,2)
            if 4*(raw[j]-raw[i])>=n*sum(weight) and live[j]<=live[i]]
    assert len(broken)==best,(tag,broken,best)
    return dict(tag=tag,space=space,d=len(drop),drop='|'.join(names[k] for k in drop),individual=len(K),
        joint=best,nodes=steps,weights=weight,broken=broken,directions=[(names[x[0]],names[x[1]]) for x in K])

if __name__=='__main__':
    from data import wei
    def archives():
        for f in sorted(Path('inputs').glob('genetic*performance*.csv')):
            t=pd.read_csv(f).sort_values(['DataSet','op','method'])
            names=sorted(t.method.unique());m=len(names)
            assert not t.duplicated(['DataSet','op','method']).any()
            assert t.groupby(['DataSet','op']).size().eq(m).all()
            assert (t.method.to_numpy().reshape(-1,m)==names).all()
            R=t.filter(regex='^Rank_').to_numpy().reshape(-1,m,len(t.filter(regex='^Rank_').columns)).transpose(0,2,1)
            yield f.stem.replace('_performance_top','_'),R,names
    out=[]
    for tag,R,names in archives():
        for space in ['uniform','near','simplex']:
            ans=depth(R,names,[names.index('CPA')],space,tag)
            out.append(ans)
            print('correction',tag,space,ans['individual'],ans['joint'],ans['weights'],ans['broken'],flush=True)
    Path('results/correction.json').write_text(json.dumps(out,indent=1))
    out=[]
    for tag,R,names,*_ in wei():
        C=matrix(R);t=time.time()
        for d in [1,2]:
            for space in ['near','simplex']:
                A=[depth(R,names,list(D),space,tag,C) for D in combinations(range(len(names)),d)]
                out+=A
                print(tag,d,space,max(j['individual'] for j in A),max(j['joint'] for j in A),sum(j['nodes'] for j in A),time.time()-t,flush=True)
        Path('results/joint.json').write_text(json.dumps(out))
    f=pd.DataFrame(out)
    f.groupby(['tag','d','space'])[['individual','joint']].max().to_csv('results/joint.csv')
    print(f.groupby(['tag','d','space'])[['individual','joint']].max().groupby(['d','space']).sum())
