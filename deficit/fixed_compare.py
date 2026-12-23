"""Fixed surviving template, optional departure, full simplex, quarter rank.
Compare one per-reader correction with three across. Smaller deficits are ignored.
"""
import sys, json, csv
from pathlib import Path
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds, linprog
from scipy.sparse import csr_matrix
sys.path.insert(0,str(Path.cwd()))
from menus import replay as r
B=Path.cwd()
I=Path(sys.argv[1]).resolve()
O=Path(sys.argv[2]).resolve()
r.I,r.O=I,O
def one(tag):
    raw,meta=r.extract(tag,False)
    C,P,old,q,post,ids=r.compute(raw,meta)
    n=meta['summary']['n']
    assert np.array_equal(C,np.load(B/'results'/(tag+'.npz'))['C'])
    a,b=np.array(P).T
    m=len(meta['names'])
    diff=np.transpose(C[:,b,:]-C[:,a,:],(2,1,0))
    profiles=[]
    for d in range(-1,m):
        z=np.concatenate((old[None],old[None]+diff[np.arange(m)!=d]))
        if d>=0:z-=diff[d]
        z[:,(a==d)|(b==d),:]=1
        profiles.append(z)
    Z=np.concatenate(profiles)
    rows=[]
    for den,delta in ((1,0),(20,1)):
        L=den*Z+delta*n
        losses=r.loss_matrix(q,L)
        E=r.shared(tag,q,L,r.graph(losses))
        sel=r.blocks.solve(O/'independent',P,E)['chosen']
        assert not any(i in sel and j in sel for i,j in E)
        proof=r.IntegerProof(len(P),E)
        proof.rule_out([(proof.universe,len(sel)+1)])
        proof.partition.cache_clear()
        A=np.unique(losses[losses.sum(axis=1)>3],axis=0).astype(np.int64)
        M=csr_matrix(A)
        result=milp(-np.ones(len(P)),integrality=1,bounds=Bounds(0,1),constraints=LinearConstraint(M,-np.inf,3),options={'mip_rel_gap':0})
        assert result.success
        x=np.rint(result.x).astype(int)
        assert np.isin(x,[0,1]).all() and np.all(losses@x<=3)
        lp=linprog(-np.ones(len(P)),A_ub=M,b_ub=np.full(len(A),3),bounds=(0,1),method='highs')
        assert lp.success
        unit=10**8
        y=np.rint(-lp.ineqlin.marginals*unit).astype(np.int64)
        assert np.all((0<=y)&(y<=unit)) and len(y)<=1000
        ub=(3*int(y.sum())+int(np.maximum(0,unit-y@A).sum()))//unit
        assert sum(x)<=ub
        rows.append((tag,den,len(sel),int(sum(x)),ub))
        (O/f'{tag}-{den}.json').write_text(json.dumps(dict(pairs=P,per=sel,across=np.flatnonzero(x).tolist(),dual=y.tolist(),unit=unit)))
    print(rows,flush=True)
    return rows
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    with ProcessPoolExecutor(3) as pool: data=list(pool.map(one,r.blocks.VIEWS))
    with (O/'fixed_audit.csv').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['view','den','one_per','three_across_lower','three_across_upper'])
        for group in zip(*data):
            w.writerows(group)
            w.writerow(['total',group[0][1],*map(sum,list(zip(*group))[2:])])

