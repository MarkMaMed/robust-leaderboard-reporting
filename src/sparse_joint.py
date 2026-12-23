"""Sparse candidate index for exact D-specific depth at caps one and two."""
from pathlib import Path
from itertools import combinations,permutations
from fractions import Fraction
from time import perf_counter
import numpy as np,pandas as pd,json
from core import matrix,vertices
from joint import clip
def search(R):
    start=perf_counter()
    n,g,m=R.shape; C=matrix(R); raw=C.sum(2)
    # Build a sparse map from exact departure sets to qualifying loss regions.
    active={}; eligible=0; vulnerable=0
    left,right=np.triu_indices(m,1)
    for a,b in permutations(range(m),2):
        D=C[:,b]-C[:,a]
        found=set();live=False
        for w in vertices(D,n,'simplex',Fraction(1,4)):
            live=True
            z=w@D; lead=z.sum()
            z[[a,b]]=-int(abs(z).sum()+1)
            if max(z)<lead and np.partition(z,-2)[-2:].sum()<lead:continue
            for j in np.flatnonzero(z>=lead):found.add((int(j),))
            for j in np.flatnonzero(z[left]+z[right]>=lead):
                found.add((int(left[j]),int(right[j])))
        eligible+=live
        vulnerable+=bool(found)
        for S in sorted(found):
            active.setdefault(S,[]).append((a,b))
    indexed=perf_counter()
    basis=[(tuple(int(i==j) for j in range(g)),(1<<g)-1-(1<<i)) for i in range(g)]
    ans=[];nodes=0
    for S,K in sorted(active.items()):
        H=raw-C[:,:,S].sum(2)
        best=0;weight=None
        def visit(P,remaining,level):
            nonlocal best,weight,nodes
            nodes+=1
            if level>best:best=level;weight=P[0][0]
            if level+len(remaining)<=best:return
            bit=1<<(g+2*level)
            edges=[]
            for a,b in remaining:
                P1=clip(P,(4*(raw[:,b]-raw[:,a])-n).tolist(),bit)
                if P1:P1=clip(P1,(H[:,a]-H[:,b]).tolist(),bit<<1)
                if P1:edges.append(((a,b),P1))
            edges.sort(key=lambda e:len(e[1]))
            for j,(p,Q) in enumerate(edges):
                if level+len(edges)-j<=best:break
                visit(Q,[a for a,_ in edges[j+1:]],level+1)
        visit(basis,K,0)
        assert best>0 and weight
        # Independent integer score check over all surviving pairs, including those pruned.
        def totals(M):
            return [sum(x*int(y) for x,y in zip(weight,row)) for row in M.T]
        A,B=totals(raw),totals(H)
        pairs=[(a,b) for a,b in permutations([x for x in range(m) if x not in S],2)
               if 4*(A[b]-A[a])>=n*sum(weight) and B[b]<=B[a]]
        assert len(pairs)==best and set(pairs)<=set(K)
        ans.append(dict(D=S,I=len(K),J=best,weights=weight,pairs=pairs))
    # A common edge or singleton change is unsafe exactly when it appears here.
    t=perf_counter()
    return dict(m=m,n=n,g=g,N=eligible,U=vulnerable,I=max([e['I'] for e in ans]+[0]),
                J=max([e['J'] for e in ans]+[0]),active=len(ans),nodes=nodes,
                total=m*(m+1)//2,index_s=indexed-start,search_and_verify_s=t-indexed),ans
if __name__=='__main__':
    out=[];examples={}
    for m in [32,64,128]:
        rng=np.random.default_rng(93)
        R=rng.normal(size=(128,4,m))+.5*rng.normal(size=(1,4,m))
        r,L=search(R)
        print(r,flush=True);out.append(r);examples[m]=L
    pd.DataFrame(out).to_csv('results/sparse.csv',index=False)
    Path('results/sparse_witnesses.json').write_text(json.dumps(examples,indent=1))
