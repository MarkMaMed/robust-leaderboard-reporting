"""Necessary no-replacement screens allowing zero or one adjacent tie.
Run with Python 3.10+ in the distributed directory. No solver required.
"""
import csv
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
def check(mode):
    board=Path(__file__).resolve().parents[1]/'public_board/arc_vcc_2025_generalist_published_25.csv'
    with board.open() as h:
        rows=list(csv.reader(h))[1:]
    assert [int(r[1]) for r in rows]==list(range(1,26))
    lower=[min((sign*F(t) for t in values if t),default=F(0))-1 for sign,values in zip((1,1,-1,1,1,1,1),zip(*(r[2:] for r in rows)))]
    x={int(r[1]):tuple(sign*F(t) if t else (0 if mode=='zero' else last)
          for sign,t,last in zip((1,1,-1,1,1,1,1),r[2:],lower)) for r in rows}
    singles=set()
    pairs=set()
    for e in x:
        beats={a:sum(i>j for i,j in zip(x[e],x[a])) for a in x if a!=e}
        for tie in range(25):
            # The nonzero index specifies the only permitted tied boundary.
            ok=[]
            for a,b in combinations(beats,2):
                if a==tie and b==a+1: continue
                lower=max(1,b-a-int(a<=tie<b))
                if beats[b]-beats[a]>=lower+2:
                    ok.append((a,b))
                    if tie==0: singles.add((e,a,b))
            pairs.update((tie,e,p,q) for p,q in combinations(ok,2))
    if singles!={(2,19,20),(25,19,20)} or pairs!={(18,2,(18,20),(19,20))}:
        raise ValueError((singles,pairs))
    print(mode,"strict necessary singles",sorted(singles),"at most one tie necessary pairs",sorted(pairs))
if __name__=="__main__":
    for mode in ("zero","last"): check(mode)
