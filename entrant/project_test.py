"""Exhaustive phase-space checks of projected threshold tests."""
from projected import decide, bracket, baseline
from fractions import Fraction as Q
from itertools import product
from random import Random
from sparse import poly,dot
from math import lcm
from collections import Counter
def brute(f,h,x,y,c,q,rho,epsilon=0):
    q=baseline(q)
    def proj(row):
        row=[Q(v)-epsilon for v in row]
        clear=lcm(*(v.denominator for v in row))
        v=[int(d*clear) for d in row]
        return [(rho.denominator-rho.numerator)*dot(q,v)+rho.numerator*sum(q)*j for j in v]
    for k in product(*(range(u+1) for u in c)):
        V=(f,h,[-i-j for i,j in zip(x,k)],[j-i for i,j in zip(y,k)])
        if poly(len(q),[proj(row) for row in V]):return True
    return False
def main():
    if not __debug__:raise SystemExit('Use assertions')
    totals=Counter()
    # A large-coefficient infeasible instance on which blindly assuming bound 5 is unsafe.
    case=([19,-20],[1,1],[-1,-1],[-1,-1],[0,0],[41,39],Q(0))
    assert not brute(*case) and not decide(*case)
    assert bracket(*case,Q(1,4))==('no',80)
    rng=Random(20270912)
    for g in range(1,8):
        for rho in (Q(0),Q(1,4),Q(1,2),Q(1)):
            for _ in range(25):
                f,h,x,y=[[rng.randint(-3,3) for _ in range(g)] for i in range(4)]
                c=[rng.randint(0,2 if g<=4 else 1) for _ in range(g)]
                q=[rng.randrange(12) for _ in range(g)]
                if not sum(q):q[0]=1
                for stress in range(2):
                    weights=[q[i]*100003+i+1 for i in range(g)] if stress else q
                    data=(f,h,x,y,c,weights,rho)
                    ok=brute(*data)
                    assert bool(decide(*data))==ok
                    outcome,K=bracket(*data,Q(1,4))
                    assert outcome=='unresolved' or (outcome=='yes')==ok
                    if outcome=='unresolved':
                        assert brute(*data,Q(-1,4)) and not brute(*data,Q(1,4))
                    totals[stress,'n']+=1
                    totals[stress,'feasible']+=ok
                    totals[stress,outcome]+=1
                    totals[stress,'coarsened']+=int(rho<1 and K<sum(baseline(weights)))
                    if stress:
                        for shift in (Q(1,4),Q(-1,4)):
                            assert bool(decide(*data,shift))==brute(*data,shift)
    print(totals)
    rng=Random(2107)
    for i in range(120):
        g=rng.randrange(1,7)
        forms=[[Q(rng.randint(-25,25),rng.randint(1,7)) for _ in range(g)] for h in range(4)]
        case=(*forms,[rng.randint(0,1) for _ in range(g)],[Q(rng.randint(1,9),rng.randint(1,10)) for _ in range(g)],Q(i%11,10))
        d=Q(rng.randrange(-6,7),7)
        assert bool(decide(*case,d))==brute(*case,d)
    print('120 rational shifted checks and coefficient regression passed')
    # Stress the projected solver with the bit lengths from the reduction.
    # Identical non-item criteria are combined into their two totals after
    # extracting their unique minimum cuts. Splitting the residual among
    # such copies gives exactly the same attainable gaps as the single group.
    import itertools
    tests=0
    for k in range(1,4):
        for values in itertools.combinations_with_replacement(range(1,5),k):
            g=12*k
            B=(sum(values)+1)*2**(g+4)
            v=[B+u for u in values]+[B]*k
            R=sum(v); e=Q(1,128*R)
            q=[Q(u,8*R) for u in v]+[Q(1,16)+e,Q(9,16)-e]
            f=[Q(-5,4)]*(2*k)+[Q(-9,4),Q(7,4)]
            x=[-2]*(2*k)+[-3,2]
            y=[-1]*(2*k)+[-3,2]
            c=[1]*(2*k)+[0,0]
            ok=any(2*sum(u)==sum(values) for j in range(k+1) for u in itertools.combinations(values,j))
            for eps in (0,e):
                assert bool(decide(f,f,x,y,c,q,Q(1,4),eps))==ok
                tests+=1
    print('Grouped high-precision reduction cross-checks',tests)
if __name__=='__main__':main()
