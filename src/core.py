"""Integer certificates for rank averages. C[g,i,k] counts strict wins of k over i."""
import numpy as np
from itertools import permutations,combinations
from fractions import Fraction

def matrix(R,mid=False):
    # cases x metrics x methods, smaller better. Midrank counts are in HALF
    # rank units. The sole midrank call in audit.py therefore uses 2*n.
    # All witness and joint-search routines use unscaled competition ranks.
    assert np.isfinite(R).all()
    B=(R[:,:,:,None]>R[:,:,None,:]).sum(0,dtype=np.int64)
    if mid:
        T=len(R)-B-B.transpose(0,2,1)
        B=2*B+T-np.eye(B.shape[-1],dtype=np.int64)*len(R)
    return B

def domain(g,space):
    eye=np.eye(g,dtype=np.int64)
    if isinstance(space,Fraction):
        if not 0 <= space <= 1: raise ValueError(space)
        if space == 0: return np.ones((1,g),dtype=np.int64)
        a,b=space.numerator,space.denominator
        return b-a+a*g*eye
    if space=='uniform':return np.ones((1,g),dtype=np.int64)
    if space=='positive':return 3*g*eye+1
    if space=='near':return g*eye+3
    if space in ('simplex','axes'):return eye
    raise ValueError(space)

def vertices(D,n,space,tau):
    # Equal denominators across generating vertices
    W=domain(len(D),space)
    s=(W@D.sum(1))*tau.denominator-tau.numerator*n*W.sum(1)
    for v in W[s>=0]:yield v
    if space=='axes':return
    for i in np.flatnonzero(s>0):
        for j in np.flatnonzero(s<0):
            w=s[i]*W[j]-s[j]*W[i]
            yield w//np.gcd.reduce(w)

def cert(C,n,space='simplex',tau=Fraction(1,4)):
    g,m,_=C.shape
    assert C.dtype==np.int64 and tau>0
    den=space.denominator if isinstance(space,Fraction) else 4
    # Integer bound for both crossing construction and matrix products.
    assert 8*den**2*(int(g)**2)*(int(n)**2)*int(m)**2*(tau.denominator+tau.numerator)<2**62
    pairs=[];rows=[];meta=[];num=0
    for a,b in permutations(range(m),2):
        D=C[:,b]-C[:,a]
        live=False
        for w in vertices(D,n,space,tau):
            num+=1; live=True
            z=w@D
            # Endpoints are present even when neither is mandatory
            v=np.maximum(z,0);v[[a,b]]=0
            floor=int(z.sum()-v.sum())
            if floor<=0:
                rows.append(v);meta.append((a,b,w,z,1-floor))
        if live:pairs.append((a,b))
    return dict(V=np.array(rows,dtype=np.int64).reshape(-1,m),r=np.array([x[-1] for x in meta],dtype=np.int64),meta=meta,pairs=pairs,num=num)

def masks(m):
    if m>18: raise ValueError("exact subset implementation limited to 18 models")
    return ((np.arange(2**m,dtype=np.int64)[:,None]>>np.arange(m))&1)

def optimize(c,B):
    m=B.shape[1];V,r=c['V'],c['r']
    ok=np.ones(len(B),bool)
    for j in range(0,len(r),32):
        x=np.flatnonzero(ok)
        ok[x]=(B[x]@V[j:j+32].T>=r[j:j+32]).all(1)
    sol=np.flatnonzero(ok)
    sz=B[sol].sum(1)
    return B[sol[np.argmin(sz)]],int((sz==sz.min()).sum()),ok

def greedy(c):
    V,r=c['V'],c['r']
    x=np.zeros(V.shape[1],dtype=np.int64)
    while True:
        deficit=np.maximum(0,r-V@x)
        if not deficit.any():return x
        benefit=(np.minimum(deficit[:,None],V)/r[:,None]).sum(0)
        benefit[x>0]=-1
        x[benefit.argmax()]=1

def fail(c,X):
    V,r=c['V'],c['r']
    return {tuple(c['meta'][i][:2]) for i in np.flatnonzero(V@X<r)}

def brute(c,B):
    # Feasible subrosters by direct evaluation. Upward condition by Boolean cube DP.
    m=B.shape[1]
    good=np.ones(len(B),bool)
    pair=set()
    for a,b,w,z,rhs in c['meta']:
        idx=(B[:,a]+B[:,b]==2)
        bad=idx & (B@z<=0)
        if bad.any():pair.add((a,b))
        good[bad]=False
    roster=good.copy()
    for j in range(m):
        p=good.reshape(-1,2,1<<j)
        p[:,0]&=p[:,1]
    return good,roster,pair

def minimal_witnesses(c,n,names):
    best={}
    for a,b,w,z,rhs in c['meta']:
        order=[int(j) for j in np.argsort(-z,kind='stable') if j!=a and j!=b and z[j]>0]
        loss=z[order].cumsum()
        d=int(np.searchsorted(loss,z.sum()))+1
        if (a,b) in best and best[a,b]['d']<=d: continue
        assert loss[d-1]>=z.sum()
        den=int(n*w.sum())
        best[a,b]=dict(a=names[a],b=names[b],d=d,drop=[names[j] for j in order[:d]],
                      weight=w.tolist(),before=int(z.sum())/den,after=int(z.sum()-loss[d-1])/den)
    return list(best.values())
