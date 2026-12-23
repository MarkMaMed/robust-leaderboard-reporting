"""Exact optimization over metric weights of the form (1-rho)q + rho*lambda.

Each array is indexed by criterion. f,h are original qualification slacks.
At integer k in 0..c the new gaps are x+k,y-k. All four forms are in the
same units (rank sums if using unnormalized inputs). All inputs can be rational
except integer c. The normalized baseline is q/sum(q). See README.md.
"""
from bisect import bisect_left
from fractions import Fraction as Q
from itertools import combinations, product
from math import gcd, lcm, ceil, floor
from sparse import poly, dot

def dp(keys, q, c):
    # Parent pointers reconstruct counts without copying g-vectors at each step.
    root={0:None}
    for j in keys:
        if c[j]==0 or q[j]==0:continue
        nxt=dict(root)
        for s,path in root.items():
            for t in range(1,c[j]+1):
                nxt.setdefault(s+t*q[j],(j,t,path))
        root=nxt
    return root

def baseline(q):
    q=list(map(Q,q))
    if not q or min(q)<0 or not sum(q):raise ValueError("invalid baseline")
    common=lcm(*(v.denominator for v in q))
    z=[int(v*common) for v in q]
    d=gcd(*z)
    return [v//d for v in z]

def decide(f,h,x,y,c,q,rho,threshold=0):
    """Return homogeneous integer weights and integral counts, or None.
    All four signed slacks must be at least threshold (a rational).
    """
    q=baseline(q)
    rho=Q(rho)
    g=len(q)
    if not (len(f)==len(h)==len(x)==len(y)==len(c)==g and 0<=rho<=1):
        raise ValueError("dimensions or mixing fraction")
    if any(v<0 or int(v)!=v for v in c):raise ValueError("non-integer or negative cap")
    c=list(map(int,c))
    f,h,x,y=([Q(v) for v in row] for row in (f,h,x,y))
    e=Q(threshold)
    scale=lcm(e.denominator,*(d.denominator for row in (f,h,x,y) for d in row))
    F,H,X,Y=([int(scale*(d+sign*e)) for d in row] for row,sign in ((f,-1),(h,-1),(x,1),(y,1)))
    def witness(w,K,path):
        k=K.copy()
        while path is not None:
            j,v,path=path
            k[j]=v
        assert sum(w)>0 and all(0<=v<=u for v,u in zip(k,c))
        assert min(dot(w,F),dot(w,H),-dot(w,X)-scale*dot(w,k),-dot(w,Y)+scale*dot(w,k))>=0
        assert all(Q(v,sum(w))>=(1-rho)*Q(u,sum(q)) for v,u in zip(w,q))
        return w,k
    if not rho:
        if min(dot(q,F),dot(q,H))<0:return
        lo=ceil(Q(dot(q,Y),scale))
        hi=floor(Q(-dot(q,X),scale))
        if lo>hi:return
        states=dp(range(g),q,c)
        z=next((v for v in states if lo<=v<=hi),None)
        if z is not None:return witness(q,[0]*g,states[z])
        return
    a=rho.numerator*sum(q)
    t=rho.denominator-rho.numerator
    p=t*scale
    base=[t*dot(q,z) for z in (F,H,X,Y)]
    for size in range(1,min(g,4)+1):
        for S in combinations(range(g),size):
            L=[base[0]+a*F[j] for j in S]
            M=[base[1]+a*H[j] for j in S]
            if not poly(size,[L,M]):continue
            states=dp((j for j in range(g) if j not in S),q,c) if p else {0:None}
            ordered=sorted(states)
            for vals in product(*(range(c[j]+1) for j in S)):
                v=p*sum(q[j]*i for j,i in zip(S,vals))
                A=[-base[2]-v-a*(X[j]+scale*i) for j,i in zip(S,vals)]
                B=[base[3]-v+a*(Y[j]-scale*i) for j,i in zip(S,vals)]
                # B.lambda <= p*z <= A.lambda. Project once, then search reachable sums.
                vertices=poly(size,[L,M,A,[p*ordered[-1]-b for b in B],[u-v for u,v in zip(A,B)]])
                if not vertices:continue
                z=0
                if p:
                    lo=ceil(min(Q(dot(B,u),p*sum(u)) for u in vertices))
                    hi=floor(max(Q(dot(A,u),p*sum(u)) for u in vertices))
                    i=bisect_left(ordered,lo)
                    if i==len(ordered) or ordered[i]>hi:continue
                    z=ordered[i]
                u=poly(size,[L,M,[b-p*z for b in A],[p*z-b for b in B]])[0]
                w=[int(t*b*sum(u)) for b in q]
                k=[0]*g
                for j,hj,val in zip(S,u,vals):
                    w[j]+=int(a*hj)
                    k[j]=val
                return witness(w,k,states[z])

def bracket(f,h,x,y,c,q,rho,epsilon):
    """Certified yes / no / unresolved for the weak decision, in array units.
    The grid is input-dependent. For normalized rank gaps, convert epsilon
    to summed rank units before calling. No floating arithmetic is used.
    """
    q=baseline(q);g=len(q);eps=Q(epsilon);rho=Q(rho)
    if not 0<=rho<=1 or eps<=0:raise ValueError("invalid radius or precision")
    f,h,x,y=([Q(v) for v in row] for row in (f,h,x,y))
    # Absolute coefficient bound applies to every allowed k. Includes both endpoints.
    bound=max(abs(Q(v)) for row in (f,h,x,y,[a+b for a,b in zip(x,c)],[a-b for a,b in zip(y,c)]) for v in row)
    K=max(1,ceil(g*(1-rho)*bound/eps))
    if K>=sum(q) or rho==1:
        ok=decide(f,h,x,y,c,q,rho)
        return ("yes" if ok else "no"),sum(q) if rho!=1 else 1
    v=[Q(K*u,sum(q)) for u in q]
    b=list(map(floor,v))
    for i in sorted(range(g),key=lambda i:v[i]-b[i],reverse=True)[:K-sum(b)]:b[i]+=1
    err=sum(abs(Q(r,K)-Q(s,sum(q))) for r,s in zip(b,q))*(1-rho)*bound
    # If the parts sum to r, the largest r sum to >= r*r/g; L1 <= 2r(1-r/g)/K.
    assert sum(b)==K and 2*err<=eps
    if decide(f,h,x,y,c,b,rho,err):return "yes",K
    if not decide(f,h,x,y,c,b,rho,-err):return "no",K
    return "unresolved",K
