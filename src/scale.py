"""Synthetic deterministic size stress. HiGHS status backed by integer feasibility and elementary lower bounds."""
import time,json,numpy as np,pandas as pd
from core import matrix,cert,optimize,masks
from fixed import make_profile
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import csr_matrix
def solve(tag,R):
 n,g,m=R.shape
 t0=time.perf_counter();C=matrix(R);c=cert(C,n);V,r=c['V'],c['r'];t1=time.perf_counter()
 must=np.zeros(m,bool)
 for j in range(len(r)):
    must |= V[j].sum()-V[j]<r[j]
 keep=(V@must.astype(np.int64)<r)
 x=must.astype(np.int64)
 if keep.any():
    res=milp(np.ones(m),integrality=np.ones(m),bounds=Bounds(x,np.ones(m)),
        constraints=LinearConstraint(csr_matrix(V[keep]),r[keep],np.inf),
        options=dict(mip_rel_gap=0.,time_limit=15.))
    if res.x is None:x=np.ones(m,dtype=np.int64)
    else:x=np.rint(res.x).astype(np.int64)
    status=int(res.status);lb=float(getattr(res,'mip_dual_bound',None) or must.sum())
 else:status=0;lb=int(must.sum())
 t2=time.perf_counter()
 assert (V@x>=r).all()
 if m<=16:assert int(x.sum())==optimize(c,masks(m))[0].sum()
 if tag=='K4':assert x.sum()==3*(m//16)
 return dict(source=tag,m=m,n=n,g=g,rows=len(r),forced=int(must.sum()),cost=int(x.sum()),lb=lb,status=status,build=t1-t0,solve=t2-t1,bytes=V.nbytes+r.nbytes)
out=[]
for count in [1,4,8]:
 from itertools import combinations
 # Disjoint copies need no search for an incidence colouring. Share the matching slots across copies.
 R0=make_profile(4,list(combinations(range(4),2)))
 # Alternate order between each ballot and its block reverse so all cross-copy comparisons balance.
 R=np.concatenate([R0+16*np.where(np.arange(24)%2==0,j,count-j-1)[:,None,None] for j in range(count)],axis=2)
 out.append(solve('K4',R))
 print(out[-1],flush=True)
for m in [16,32,64]:
 for seed in range(3):
    rng=np.random.default_rng(93+seed)
    R=rng.normal(size=(128,4,m))+.5*rng.normal(size=(1,4,m))
    out.append(dict(seed=93+seed,**solve('normal',R)))
    print(out[-1],flush=True)
pd.DataFrame(out).to_csv('results/scale.csv',index=False)
