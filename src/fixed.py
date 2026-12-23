"""Realizable 24-case hardness construction, one criterion, strict ballots."""
import numpy as np
from itertools import combinations
from core import matrix,cert,masks,optimize

def make_profile(n,E):
    # Backtracking only for this fixed-size unit test. A production reduction
    # can edge-colour the bipartite incidence graph by matching decomposition.
    used=[set() for j in range(n+len(E))]
    edge=[(x,n+j) for j,e in enumerate(E) for x in e]
    colour={}
    def paint(k):
        if k==len(edge):return True
        x,e=edge[k]
        for h in sorted(set(range(3))-used[x]-used[e]):
            colour[x,e]=h
            used[x].add(h);used[e].add(h)
            if paint(k+1):return True
            used[x].remove(h);used[e].remove(h)
        return False
    assert paint(0)
    slots=[[] for _ in range(12)]
    for j,uv in enumerate(E):
        a=n+2*j;b=a+1
        for x in uv:
            t=colour[x,n+j]*4
            for h in [t,t+1]:slots[h].append((a,x))
            for h in [t+2,t+3]:slots[h].append((x,b))
        rest,=set(range(3))-used[n+j]
        slots[4*rest].append((b,a))
    orders=[];m=n+2*len(E)
    for matching in slots:
        left=set(range(m))
        for i,j in matching:left.remove(i);left.remove(j)
        blocks=matching+[(i,) for i in sorted(left)]
        orders.extend([sum(B,()) for B in [blocks,blocks[::-1]]])
    return np.argsort(np.array(orders),axis=1)[:,None,:]
def run():
    edge=list(combinations(range(4),2))
    total=0
    for bit in masks(6)[1:]:
        E=[e for e,t in zip(edge,bit) if t]
        R=make_profile(4,E);m=R.shape[2]
        assert R.shape[0]==24
        assert np.all(R.sum(0)[0]-12*(m-1)==np.array([0]*4+[-3,3]*len(E)))
        B=masks(m)
        expect=np.logical_and.reduce([(B[:,i]+B[:,j])>0 for i,j in E])
        c=cert(matrix(R),24)
        assert len(c['pairs'])==len(E)**2
        # A missed edge breaks its own direction for a roster including pair and all anchors.
        assert np.array_equal(expect,optimize(c,B)[-1])
        assert np.array_equal(expect,(B@c['V'].T>=c['r']-1).all(1))
        total+=len(B)
    print('profiles',len(masks(6))-1,'masks per tie policy',total,'decision checks',2*total)
if __name__=='__main__':run()
