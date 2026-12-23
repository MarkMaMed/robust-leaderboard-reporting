"""Midrank effects, using half-rank integer units."""
from itertools import product
from collections import Counter

def frontier(points):
    return sorted({v for v in points if not any(u!=v and u[0]<=v[0] and u[1]<=v[1] for u in points)})
def effects(row):
    out=set()
    for score in range(-1,8):
        a,b,c,d=[2*int(score<2*v)+int(score==2*v) for v in row]
        out.add((b-a,d-c))
    return tuple(frontier(out))
def classify(p):
    assert len(p) in (1,2,3)
    x,y=p[0]
    assert not (x%2 or y%2)
    if len(p)>1:assert p[-1]==(x+2,y-2)
    if len(p)==3:assert p[1]==(x+1,y-1)
    return x,y,int(len(p)>1),len(p)==3
def check(group):
    X,Y,C,H=map(sum,zip(*(classify(v) for v in group)))
    direct={(0,0)}
    for options in group:
        direct={(x+u,y+v) for (x,y) in direct for u,v in options}
    assert set(frontier(direct))=={(X+i,Y-i) for i in range(0,2*C+1,1 if H else 2)}
def main():
    if not __debug__:raise SystemExit("Assertions required")
    types=Counter(effects(row) for row in product(range(4),repeat=4))
    for p in types:classify(p)
    checks=0
    for group in product(types,repeat=3):
        check(group)
        checks+=1
    print(sum(types.values()),"tuples",len(types),"types",checks,"triples")
    print(types)
if __name__=='__main__':main()
