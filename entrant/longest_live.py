"""Maximize equal-weight coverage while requiring maximum total list length."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import gzip,csv,sys,json
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
D=Path(__file__).resolve().parent
root=D.parent
sys.path.insert(0,str(root))
from live.verify import IntegerProof

def load(f):
    with gzip.open(f,'rt') as stream:return json.load(stream)

def run(rec, extra, policy, separate):
    nrec=rec['results'][policy]
    tag=rec['tag']
    names=rec['names']
    with np.load(root/'results'/(tag+'.npz')) as f:C=f['C'].astype(np.int64)
    meta=json.loads((root/'results'/(tag+'.json')).read_text())
    assert names==meta['names']
    n=meta['summary']['n']
    g=len(C)
    C=C.sum(axis=0)
    m=len(names)
    ranks=C.sum(axis=1)
    pairs=rec['pairs']
    idx=[i for i,(a,b) in enumerate(pairs) if 4*(ranks[b]-ranks[a])>=n*g]
    active=set(idx)
    idx=list(range(len(pairs)))
    key='relaxed_one' if separate else 'exact_one'
    with (D/'relaxed_views.csv').open() as f:
        lengths=[int(r[key]) for r in csv.DictReader(f) if (r['tag'],r['space'],r['policy'])==(tag,rec['space'],policy)]
    target,=lengths
    inv={i:j for j,i in enumerate(idx)}
    N=len(idx)
    old_edges=nrec['witnesses']+(extra if separate else [])
    E={(inv[i],inv[j]) for i,j,*_ in old_edges if i in inv and j in inv}
    masks=set()
    contexts=[]
    for d in range(-1,m if policy=='both' else 0):
        post=ranks-C[:,d] if d>=0 else ranks
        alive=[];risky=[]
        for j,i in enumerate(idx):
            a,b=pairs[i]
            if i not in active or d in (a,b):continue
            alive.append(j)
            # Tying b realizes the lowest individual gap contribution for a over b.
            if post[b]-post[a]-C[a,b]<=0:risky.append(j)
        if separate:assert all((i,j) in E for i,j in combinations(risky,2))
        u=sum(1<<j for j in alive)
        for mask in ([u^(1<<i) for i in risky] or [u]):masks.add(mask)
        contexts.append((d,alive,risky))
    # A mask contained in another dominates it as a lower quota.
    masks=sorted(mask for mask in masks if not any(v!=mask and (mask&v)==v for v in masks))
    M=np.zeros((len(E)+len(masks),N+1),dtype=np.int64)
    for i,(a,b) in enumerate(sorted(E)):M[i,[a,b]]=1
    for i,mask in enumerate(masks,len(E)):
        M[i,:N]=[-((mask>>j)&1) for j in range(N)]
        M[i,N]=1
    rhs=np.r_[np.ones(len(E)),np.zeros(len(masks))]
    M=np.vstack((M,np.r_[-np.ones(N,dtype=np.int64),0]))
    rhs=np.r_[rhs,-target]
    for presolve in [True,False]:
        result=milp(c=np.r_[np.zeros(N),-1],integrality=np.ones(N+1),
            bounds=Bounds(0,np.r_[np.ones(N),N]),constraints=LinearConstraint(csr_matrix(M),-np.inf,rhs),
            options=dict(presolve=presolve,mip_rel_gap=0))
        if not result.success:continue
        candidate=np.rint(result.x).astype(np.int64)
        if not np.all(M@candidate<=rhs):continue
        chosen=set(np.flatnonzero(candidate[:-1]).tolist())
        assert len(chosen)==target
        assert not any(a in chosen and b in chosen for a,b in E)
        def value(u):
            d,A,R=u
            return len(set(A)&chosen)-int(bool(set(R)&chosen))
        worst=min(contexts,key=value)
        bound=value(worst)
        assert bound==candidate[-1]
        try:
            proof=IntegerProof(N,E)
            states=proof.rule_out([((1<<N)-1,target)]+[(mask,bound+1) for mask in masks])
            break
        except AssertionError:continue
    else:raise RuntimeError((tag,policy,separate))
    return dict(tag=tag,space=rec['space'],policy=policy,mode='separate' if separate else 'common',
          equal=len(active),length=target,minimum=bound,states=states,indices=[idx[j] for j in sorted(chosen)],
          worst_exit=worst[0],at_risk=[idx[j] for j in sorted(chosen.intersection(worst[2]))],quota_masks=masks)
def main():
    if not __debug__:raise SystemExit("Assertions required")
    extra=load(D/'relaxed_only_edges.json.gz')
    cases=[]
    for name,edges in sorted(extra.items()):
        rec=load(D/(name+'.json.gz'))
        for policy in ('addition','both'):
            common,sep=(run(rec,edges[policy],policy,t) for t in (False,True))

            cases.extend([common,sep])
            print(name,policy,common['minimum'],sep['minimum'],common['states'],sep['states'],flush=True)
    assert len(cases)==96
    (D/'live_longest.json').write_text(json.dumps(cases,separators=(',',':'))+'\n')
    for space in ('simplex','near'):
        for policy in ('addition','both'):
            totals=Counter()
            for r in cases:
                if (r['space'],r['policy'])==(space,policy):totals[r['mode']]+=r['minimum']
            print(space,policy,totals)
if __name__=='__main__':main()
