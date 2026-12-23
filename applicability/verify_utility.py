"""Second certificate for all three reader utility objectives. Run from the artifact root."""
from pathlib import Path
from fractions import Fraction as Q
from math import lcm
from itertools import combinations
import json

def certify(N,values,incumbent):
    # To upper-bound, repeatedly cover all remaining positive weight on a clique
    # by its minimum residual weight. Every independent set gains at most that
    # amount from this layer. Branch if the resulting bound is inconclusive.
    nodes=0
    def prove(S,t):
        nonlocal nodes
        nodes+=1
        if t<0:raise AssertionError('found better solution')
        if not S:return
        left={i:values[i] for i in S}
        total=0
        while left and total<=t:
            C=set();U=set(left)
            while U:
                i=max(U,key=lambda i:(len(U&N[i]),left[i],-i))
                C.add(i);U &= N[i]
            a=min(left[i] for i in C);total+=a
            for i in C:
                left[i]-=a
                if left[i]==0:del left[i]
        if total<=t:return
        # Partition into subsets that contain v and those that omit v.
        v=max(S,key=lambda i:(len(S&N[i]),values[i],-i))
        R=S-{v}
        prove(R-N[v],t-values[v]);prove(R,t)
    prove(set(range(len(N))),incumbent)
    return nodes

def main():
    if not __debug__:raise ValueError("Assertions required")
    root=Path(__file__).resolve().parents[1]/'results'
    a=json.loads((root/'applicable.json').read_text())
    b=json.loads((root/'one_correction.json').read_text())
    assert len(a)==len(b)==24
    tasks=nodes=0
    for obj,graph in zip(a,b,strict=True):
        assert (obj['space'],obj['tag'])==(graph['space'],graph['tag'])
        p={(i,j):Q(v) for i,j,v in obj['probabilities']}
        dirs=[tuple(d) for d in graph['directions']];n=len(dirs)
        N=[set() for _ in dirs]
        for i,j,*_ in graph['shared_edges']:N[i].add(j);N[j].add(i)
        # Equal-weight condition checked from total ranks without projecting the simplex.
        import numpy as np
        meta=json.loads((root/(obj['tag']+'.json')).read_text())
        scores=dict(zip(meta['names'],np.load(root/(obj['tag']+'.npz'))['C'].sum(axis=2).T))
        for k in ('applicability','count_tiebreak','equal'):
            points=[p[d] for d in dirs]
            if k=='equal':points=[Q(int(4*sum(scores[j]-scores[i])>=len(scores[i])*meta['summary']['n'])) for i,j in dirs]
            if k=='count_tiebreak':points=[q+n+1 for q in points]
            scale=lcm(*(v.denominator for v in points))
            values=[int(q*scale)*(n+1)+1 for q in points]
            allpicked={tuple(d) for d in obj['claims'][k]}
            assert set(p)-set(dirs)<=allpicked<=set(p)
            selected={i for i,d in enumerate(dirs) if d in allpicked}
            assert all(not N[i]&selected for i in selected)
            assert sum((p[d] for d in allpicked),Q())==Q(obj['details'][k]['exact'])
            nodes+=certify(N,values,sum(values[i] for i in selected));tasks+=1
        print(obj['tag'],obj['space'],tasks,nodes,flush=True)
    print('PASS',tasks,'weighted optima,',nodes,'proof nodes')
if __name__=='__main__':main()
