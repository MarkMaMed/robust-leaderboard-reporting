"""Select a maximal-size list of statements with at most one failure per release.
Independent of retention. All joint-edge witnesses use exact homogeneous weights.
"""
from pathlib import Path
from itertools import combinations
import numpy as np, pandas as pd, json
from core import domain
from joint import clip

def maskset(s):
    while s:
        v=s&-s
        yield v.bit_length()-1
        s-=v

def maxind(n,edges):
    # Complement clique search. Partition each remaining subgraph into cliques of
    # the conflict graph. Any independent set uses at most one item per clique.
    N=[0]*n
    for a,b in edges:
        N[a]|=1<<b; N[b]|=1<<a
    def degree(s,i):return (s&N[i]).bit_count()
    def greed():
        left=(1<<n)-1;ans=[]
        while left:
            k=min(maskset(left),key=lambda a:degree(left,a))
            ans.append(k);left&=~((1<<k)|N[k])
        return ans
    best=greed()
    initial=len(best);calls=0
    def visit(S,chosen):
        nonlocal best,calls
        calls+=1
        if not S:
            if len(chosen)>len(best):best=chosen
            return
        bound=0;unused=S;order=[]
        while unused:
            candidates=unused;bound+=1
            while candidates:
                i=max(maskset(candidates),key=lambda a:degree(candidates,a))
                unused^=1<<i
                order.append((i,bound));candidates&=N[i]
        for i,b in reversed(order):
            if len(chosen)+b<=len(best):return
            S^=1<<i
            visit(S&~N[i],chosen+[i])
    visit((1<<n)-1,[])
    assert not any(a in best and b in best for a,b in edges)
    return sorted(best),initial,calls

def risks(tag,space,events):
    C=np.load('results/'+tag+'.npz')['C']
    meta=json.load(open('results/'+tag+'.json'))
    names=meta['names'];n=meta['summary']['n'];g,m,_=C.shape
    W=domain(g,space);F=W@C.sum(2)
    full=(1<<g)-1
    simplex=[(tuple(int(i==j) for j in range(g)),full^(1<<i)) for i in range(g)]
    dirs=sorted({tuple(p) for e in events for p in e['directions']})
    edges={};union=set();tests=0
    for e in events:
        D=[names.index(t) for t in e['drop'].split('|')]
        H=F-W@C[:,:,D].sum(2)
        forms={}
        for a,b in e['directions']:
            i,j=names.index(a),names.index(b)
            l=dirs.index((a,b))
            forms[l]=((4*(F[:,j]-F[:,i])-n*W.sum(1)).tolist(),(H[:,i]-H[:,j]).tolist())
        def part(P,u,t):
            f,h=forms[u]
            return clip(clip(P,f,1<<t),h,1<<(t+1))
        old=len(edges)
        found=False
        if len(forms)<2:continue
        for x,y in combinations(sorted(forms),2):
            union.add((x,y))
            if (x,y) in edges:continue
            if e['joint']<2:continue
            tests+=1
            Q=part(part(simplex,x,g),y,g+2)
            if Q:
                w=Q[0][0]
                assert all(sum(i*j for i,j in zip(w,f))>=0 for l in [x,y] for f in forms[l])
                edges[x,y]=[e['drop'],w];found=True
        assert e['joint']<2 or found or any((x,y) in edges for x,y in combinations(sorted(forms),2))
    pick,greedy,nodes=maxind(len(dirs),edges)
    blind,blindgreedy,bnodes=maxind(len(dirs),sorted(union))
    assert len(blind)<=len(pick)
    eligible=sum(any(4*(F[:,j]-F[:,i])>=n*W.sum(1)) for i in range(m) for j in range(m))
    def cert(A):
        chosen=set(A)
        return [list(d) for i,d in enumerate(dirs) if i not in chosen]
    z=eligible-len(dirs)
    row=dict(tag=tag,space=space,eligible=eligible,zero=z,ignore_weights=z+len(blind),greedy=z+greedy,exact=z+len(pick),
             edges=len(edges),pairs=len(union),checks=tests,nodes=nodes,blind_nodes=bnodes)
    return row,dict(tag=tag,space=space,exclude=cert(pick),exclude_all_readers=cert(blind),directions=dirs,
        shared_edges=[[i,j,*v] for (i,j),v in sorted(edges.items())],common_drop_edges=sorted(union))
if __name__=='__main__':
    data=json.load(open('results/joint.json'))
    objs=[];rr=[]
    for tag in sorted(set(e['tag'] for e in data)):
        for space in ['near','simplex']:
            row,obj=risks(tag,space,[e for e in data if e['tag']==tag and e['space']==space])
            print(row,flush=True);rr.append(row);objs.append(obj)
    p=pd.DataFrame(rr)
    p.to_csv('results/one_correction.csv',index=False)
    Path('results/one_correction.json').write_text(json.dumps(objs))
    print(p.groupby('space').sum(numeric_only=True).to_string())
