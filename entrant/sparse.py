"""Finite joint insertion tests. All rank sums and inequalities use exact integers.
Run from the artifact root. The exhaustive branch is solely a proof cross-check.
"""
from fractions import Fraction as Q
from itertools import combinations,product
from pathlib import Path
from math import ceil, floor
from random import Random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from joint import clip

def primitive(a,b,c,d):
    pts={(int(k<b)-int(k<a),int(k<d)-int(k<c)) for k in (a,b,c,d)}
    assert (0,0) in pts
    f=sorted((x,y) for x,y in pts if not any((u,v)!=(x,y) and u<=x and v<=y for u,v in pts))
    assert len(f)==1 or f==[(f[0][0],f[0][1]),(f[0][0]+1,f[0][1]-1)]
    return f
def poly(n,forms):
    window=[(tuple(int(i==j) for j in range(n)),((1<<n)-1)^(1<<i)) for i in range(n)]
    for i,row in enumerate(forms):
        window=clip(window,row,1<<(n+i))
        if not window:break
    return [w for w,_ in window]
def dot(v,w):return sum(x*y for x,y in zip(v,w,strict=True))
def affine(v,S,rho):
    # evaluated at the supported translated vertices, common denominator g*den
    g=len(v);t=rho.denominator-rho.numerator
    return [t*sum(v)+g*rho.numerator*v[i] for i in S]
def pair_decision(f,h,x,y,cap,rho):
    """f,h are old eligibility slacks, x,y the new gaps at all left endpoints.
    The criterion choices are (x_i+k_i, y_i-k_i), k_i=0..cap_i.
    Returns an exact pair (weight numerator vector, choice counts), or None.
    """
    g=len(x);r=rho.numerator;t=rho.denominator-r
    assert 0<=rho<=1 and len(f)==len(h)==len(y)==len(cap)==g and g>0
    if not r:
        if min(sum(f),sum(h))<0 or max(0,sum(y))>min(sum(cap),-sum(x)):return
        left=max(0,sum(y));k=[]
        for c in cap:k.append(min(c,left));left-=k[-1]
        return [1]*g,k
    for size in range(1,min(g,4)+1):
        for S in combinations(range(g),size):
            M=sum(cap)-sum(cap[i] for i in S)
            F,H=[affine(v,S,rho) for v in (f,h)]
            if min(max(F),max(H))<0:continue
            for vals in product(*(range(1+cap[i]) for i in S)):
                k=[0]*g
                for i,c in zip(S,vals):k[i]=c
                # Outside S the unassigned choice sum z is constrained by B(u)<=t*z<=A(u).
                A=affine([-a-b for a,b in zip(x,k)],S,rho)
                B=affine([a-b for a,b in zip(y,k)],S,rho)
                constraints=[F,H,A,[t*M-b for b in B],[a-b for a,b in zip(A,B)]]
                vertices=poly(size,constraints)
                if not vertices:continue
                z=0
                if t:
                    lo=max(0,ceil(min(Q(dot(B,u),t*sum(u)) for u in vertices)))
                    hi=min(M,floor(max(Q(dot(A,u),t*sum(u)) for u in vertices)))
                    if lo>hi:continue
                    z=lo
                u=poly(size,[F,H,[a-t*z for a in A],[t*z-b for b in B]])[0]
                w=[t*sum(u)]*g
                for j,i in enumerate(S):w[i]+=r*g*u[j]
                for i in range(g):
                    if i not in S:k[i]=min(cap[i],z);z-=k[i]
                assert z==0 and min(dot(w,f),dot(w,h))>=0
                assert dot(w,x)+dot(w,k)<=0 and dot(w,y)-dot(w,k)<=0
                return w,k
def brute(f,h,x,y,cap,rho):
    g=len(x);S=tuple(range(g))
    for k in product(*(range(i+1) for i in cap)):
        if poly(g,[affine(v,S,rho) for v in (f,h,[-a-b for a,b in zip(x,k)],[b-a for a,b in zip(y,k)])]):
            return True
    return False
def partition():
    # 4 incumbents, one case, arbitrarily many criteria. Compute rank gaps by direct insertion.
    def one(order):
        def diff(a):return a.index('b')-a.index('a'),a.index('d')-a.index('c')
        pre=diff(order)
        return pre,{diff(order[:j]+'x'+order[j:]) for j in range(5)}
    f,U=one('badc'); h,V=one('acbd')
    assert f==(-1,-1) and h==(2,2)
    count=good=0
    for length in range(1,8):
        from itertools import combinations_with_replacement
        for values in combinations_with_replacement(range(1,8),length):
            T=sum(values); num=[4*a for a in values]+[3*T]
            assert all(4*sum(n*v for n,v in zip(num,[f[j]]*length+[h[j]]))>=7*T for j in (0,1))
            sums={(0,0)}
            for e,w in enumerate(num):
                sums={(a+w*s,b+w*t) for a,b in sums for s,t in (U if e<length else V)}
            feasible=any(max(x,y)<=0 for x,y in sums)
            dp=1
            for v in values:dp|=dp<<v
            assert feasible==(T%2==0 and bool((dp>>(T//2))&1))
            count+=1;good+=feasible
    print('Four-incumbent reduction',count,'instances',good,'feasible')
def main():
    if not __debug__:raise SystemExit("Assertions required")
    types=set()
    for row in product(range(4),repeat=4):types.add(tuple(primitive(*row)))
    print('256 endpoint tuples, ordinal frontiers:',sorted(types))
    rng=Random(701);tested=feasible=0
    for g in (1,2,3,4,5,6,7,8):
        for r in (Q(0),Q(1,4),Q(2,3),Q(1)):
            for _ in range(35):
                f,h,x,y=[[rng.randrange(-3,4) for _ in range(g)] for _ in range(4)]
                cap=[rng.randrange(3 if g<=5 else 2) for _ in range(g)]
                found=pair_decision(f,h,x,y,cap,r)
                assert bool(found)==brute(f,h,x,y,cap,r),(g,r,f,h,x,y,cap)
                tested+=1;feasible+=int(bool(found))
    print('Projected vs full enumeration',tested,feasible,'feasible')
    partition()
if __name__=='__main__':main()
