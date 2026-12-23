"""Independently replay all mixture-only counterexamples from raw public metric orders."""
import numpy as np,pandas as pd,json
from data import wei
from core import cert,fail,matrix
from scipy.stats import rankdata
rows=[]
for tag,R,names,cols,ds,meta in wei():
 n,g,m=R.shape
 C=matrix(R)
 c=cert(C,n)
 other=fail(cert(C,n,'axes'),np.zeros(m,int))
 for a,b in sorted(fail(c,np.zeros(m,int))-other):
    _,_,w,z,r=next(x for x in c['meta'] if x[:2]==(a,b))
    keep=[j for j in range(m) if j in [a,b] or z[j]<=0]
    def f(idx):
        t=rankdata(R[:,:,idx],axis=2,method='min').astype(np.int64)
        return int((t[:,:,idx.index(b)]-t[:,:,idx.index(a)]).sum(0)@w)
    orig=f(list(range(m)));gap=f(keep);den=int(n*w.sum())
    assert 4*orig==den and gap<=0 and gap==z[keep].sum() and np.count_nonzero(w)==2
    rows.append(dict(tag=tag,a=names[a],b=names[b],weights=w.tolist(),keep=[names[k] for k in keep],orig=orig,gap=gap,den=den))
print('boundary replays',len(rows),'strict',sum(z['gap']<0 for z in rows))
open('results/mixed.json','w').write(json.dumps(rows,indent=1))
