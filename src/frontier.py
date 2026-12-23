"""Largest original lead that can be lost at each budget. Uses rational cross-products."""
from core import *
from data import wei,external
from itertools import chain
import pandas as pd
from time import perf_counter

def frontier(C,n):
 g,m,_=C.shape
 assert int(n)**3*m**3*8 < 2**62
 B=masks(m)
 num=np.zeros(len(B),np.int64);den=np.ones(len(B),np.int64)
 for a,b in permutations(range(m),2):
    D=C[:,b]-C[:,a]
    F=D.sum(1)
    if F.max()<=0:continue
    ix=np.flatnonzero(B[:,a]&B[:,b])
    H=B[ix]@D.T
    p=num[ix];q=den[ix]
    for i in range(g):
        mask=(H[:,i]<=0)&(F[i]*q>p)
        p[mask]=F[i];q[mask]=1
    for i,j in permutations(range(g),2):
        if F[i]>=F[j] or F[j]<=0:continue
        h=H[:,i];k=H[:,j]
        u=F[i]*k-F[j]*h;v=k-h
        mask=(h<0)&(k>0)&(u*q>p*v)
        p[mask]=u[mask];q[mask]=v[mask]
    num[ix]=p;den[ix]=q
 for j in range(m):
    p=num.reshape(-1,2,1<<j);q=den.reshape(-1,2,1<<j)
    take=p[:,1]*q[:,0]>p[:,0]*q[:,1]
    p[:,0][take]=p[:,1][take];q[:,0][take]=q[:,1][take]
 return B,num,n*den

def graphcheck():
 # All labelled nonempty graphs on 4 vertices
 edges=list(combinations(range(4),2));m=6;B=masks(m)
 ranks=[]
 for u,v in edges:
    rest=sorted(set(range(4))-{u,v})
    L=[[4,u,v,5]+rest]*3+[[4,5,u,v]+rest]*4+[[5,4,u,v]+rest]*9
    L=L+[[{4:5,5:4}.get(j,j) for j in row[::-1]] for row in L]
    assert len(L)==32
    ranks.append(np.argsort(L,axis=1))
 C=matrix(np.stack(ranks,axis=1))
 for bits in masks(6)[1:]:
    for space in ['simplex','positive']:
        c=cert(C[bits.astype(bool)],32,space)
        good=optimize(c,B)[-1]
        expect=np.logical_and.reduce([B[:,i]|B[:,j] for x,(i,j) in zip(bits,edges) if x])
        assert np.array_equal(expect,good) and c['pairs']==[(4,5)]
        assert np.array_equal((B@c['V'].T>=c['r']-1).all(1),expect)
 print('graph_profiles=63 anchor_checks=16128',flush=True)

if __name__=='__main__':
 graphcheck()
 out=[]
 for tag,R,names,cols,ds,meta in chain(wei(),external()):
    C=matrix(R);n,g,m=R.shape
    s=perf_counter();B,p,q=frontier(C,n);dt=perf_counter()-s
    assert np.array_equal(4*p<q,np.load('results/'+tag+'.npz')['feasible'])
    for r in [Fraction(1,10),Fraction(1,2),Fraction(1),Fraction(2)]:
        assert np.array_equal(r.denominator*p<r.numerator*q,optimize(cert(C,n,tau=r),B)[-1])
    for b in range(m+1):
        ids=np.flatnonzero(B.sum(1)==b)
        k=ids[np.argmin(p[ids]/q[ids])]
        assert (p[k]*q[ids]<=p[ids]*q[k]).all()
        out.append(dict(tag=tag,cost=b,m=m,ceiling=p[k]/q[k],exact=str(Fraction(int(p[k]),int(q[k]))),
               anchors='|'.join(name for x,name in zip(B[k],names) if x),time=dt))
    print(tag,dt,flush=True)
 pd.DataFrame(out).to_csv('results/frontier.csv',index=False)
