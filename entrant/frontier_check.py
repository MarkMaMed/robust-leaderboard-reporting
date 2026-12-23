"""Linear frontier construction. Compare all observed profiles with the DP output."""
from pathlib import Path
import sys, json, gzip
from itertools import product
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'src'))
from run import TYPES, POINTS, frontier, profile, pareto
from data import wei

def progression(codes):
    # Compare against direct Pareto addition on tiny fixtures and
    # the grouped algorithm on large profiles.
    profiles={}
    for value,count in zip(*np.unique(codes,return_counts=True)):
        arr=TYPES[value];key=tuple(arr)
        profiles[key]=profiles.get(key,0)+int(count)
    partial=[(0,0)]
    for points,n in sorted(profiles.items(),key=lambda v:v[1]):
        a,b=points[0]
        delta=[(n*a,n*b)]
        if len(points)>1:
            dx,dy=points[1][0]-a,points[1][1]-b
            delta=[(n*a+k*dx,n*b+k*dy) for k in range(n+1)]
        partial=pareto((x+u,y+v) for x,y in partial for u,v in delta)
    return partial

def main():
    if not __debug__: raise ValueError("Assertions required")
    allcodes=[]
    for a,b,c,d in product(range(4),repeat=4):
        pts={(int(k<b)-int(k<a),int(k<d)-int(k<c)) for k in (a,b,c,d)}
        allcodes.append(sum(1<<POINTS.index(p) for p in pts))
    for c in allcodes:assert frontier(np.array([c]))==TYPES[c]
    unique={tuple(TYPES[i]):i for i in allcodes}
    assert len(unique)==7
    for x,y,z in product(unique,repeat=3):
        direct=pareto((a+c+e,b+d+f) for (a,b),(c,d),(e,f) in product(x,y,z))
        assert direct==frontier(np.array([unique[x],unique[y],unique[z]]))
    print('All',len(allcodes),'endpoint tuples and',len(unique)**3,'frontier triples passed.')
    total=0
    for tag,ranks,names,*_ in wei():
        # Union all pair identities from both weight domains and selected non-edges.
        tested=set()
        for space in ('simplex','near'):
            with gzip.open(here/f'{tag}.{space}.json.gz','rt') as fh:q=json.load(fh)
            assert list(names)==q['names']
            dirs=q['pairs']
            for policy in ('addition','both'):
                t=q['results'][policy]
                tested.update((tuple(dirs[i]),tuple(dirs[j])) for i,j,*_ in t['witnesses'])
                tested.update((tuple(dirs[i]),tuple(dirs[j])) for i in t['chosen'] for j in t['chosen'] if i<j)
        for p,r in sorted(tested):
            for c in profile(ranks,p,r).T:
                assert progression(c)==frontier(c)
                total+=1
        print(tag,len(tested),total,flush=True)
    print("PASS",total,"case-aggregated frontiers")

if __name__=='__main__':main()
