"""Optimization on subsets for up to one or two common withdrawals."""
from pathlib import Path
import pandas as pd,numpy as np,json
from core import masks
from itertools import combinations
def frontier(tag,x,space,d,base):
    raw=json.load(open('results/'+tag+'.json')); names=raw['names']; m=len(names)
    B=masks(m);N=(1<<m)-1
    X=[e for e in x if e['tag']==tag and e['d']<=d and e['space']==space]
    assert len(X)==m+(d-1)*m*(m-1)//2
    def mask(s):return sum(1<<names.index(n) for n in s.split('|'))
    drop=np.array([mask(e['drop']) for e in X])
    J=np.array([e['joint'] for e in X])
    I=np.array([e['individual'] for e in X])
    assert np.all(I>=J)
    # Compare with direct per-direction certification for every half-budget anchor set.
    possible={tuple(p) for e in X for p in e['directions']}
    assert len(possible)==base.vulnerable_unanchored
    loc={p:i for i,p in enumerate(sorted(possible))}
    z=np.zeros((len(X),len(loc)),np.int32)
    for i,e in enumerate(X):
        for p in e['directions']:z[i,loc[tuple(p)]]=1
    assert np.array_equal(z.sum(1),I)
    half=np.flatnonzero(B.sum(1)==m//2)
    free=(half[:,None]&drop)==0
    harm=(free*J).max(1)
    missed=(free@z>0).sum(1)
    assert min(missed)==base.eligible-base.exact
    first=missed.argmin()
    assert mask(base.exact_anchors)==half[first]
    optim=missed==min(missed)
    best=harm.argmin()
    def at(key):return harm[np.where(half==mask(key))[0][0]]
    return dict(tag=tag,space=space,d=d,any=len(possible),shared_roster=max(I),shared_both=max(J),joint_opt=min(harm),
            top=at(base.top_anchors),greedy=at(base.greedy_anchors),selected=harm[first],
            best_tie=min(harm[optim]),worst_tie=max(harm[optim]),loss=min(missed[harm==min(harm)])-min(missed),
            mean=harm.mean(),num_joint_opt=sum(harm==min(harm)))

if __name__=='__main__':
    x=json.load(open('results/joint.json'))
    folder='bounded'
    b=pd.read_csv(folder+'/views.csv')
    results=[frontier(r.tag,x,r.space,int(r.cap),r) for r in b.itertuples() if str(r.cap) in ['1','2']]
    y=pd.DataFrame(results)
    y.to_csv('results/shared.csv',index=False)
    print(y.groupby(['space','d']).sum(numeric_only=True).to_string())
