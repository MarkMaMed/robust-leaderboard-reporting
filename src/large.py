"""A one-criterion scaling exercise on fixed public BenchBench task tables."""
import pandas as pd, numpy as np, time, json
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix
from core import cert, matrix

def run(tag,offset):
    raw=pd.read_csv('inputs/bb/'+tag+'.tsv',sep='\t')
    d=raw.drop_duplicates(subset=raw.columns[1],keep='first').sort_values(raw.columns[1])
    R=-d.iloc[:,offset:].to_numpy(dtype=float).T[:,None,:]
    n,g,m=R.shape
    t0=time.perf_counter()
    c=cert(matrix(R),n); V,r=c['V'],c['r']
    assert len(c['meta'])==len({q[:2] for q in c['meta']})
    F=V.sum(axis=1)-r+1
    must=np.any(V>=F[:,None],axis=0)
    opt=np.flatnonzero(~must)
    P=V[:,opt]
    # Only columns that individually fail to reach F are left.
    adj=np.zeros((len(opt),len(opt)),bool)
    for row,f in zip(P,F):
        ix=np.flatnonzero(row>0)
        if len(ix)>1 and 2*row.max()>=f:
            adj[np.ix_(ix,ix)] |= row[ix,None]+row[None,ix]>=f
    np.fill_diagonal(adj,False)
    i,j=np.nonzero(np.triu(adj))
    edges=np.zeros((len(i),m),np.int64)
    edges[np.arange(len(i)),opt[i]]=edges[np.arange(len(j)),opt[j]]=1
    # Every pair of optional models is tested directly against every qualifying loss.
    for a in range(len(opt)):
        ok=np.any(P[:,a,None]+P[:,a+1:]>=F[:,None],axis=0)
        assert np.array_equal(ok,adj[a,a+1:])
    t1=time.perf_counter()
    for cap in [2,0]:
        if cap: A,b=edges,np.ones(len(i),dtype=np.int64)
        else:
            b=r-V@must.astype(np.int64)
            ix=b>0
            A=np.minimum(V[ix]*(~must),b[ix,None])
            b=b[ix]
        x=must.astype(np.int64); t2=time.perf_counter()
        if len(A):
            result=milp(np.ones(m),integrality=np.ones(m),bounds=Bounds(x,np.ones(m)),
                constraints=LinearConstraint(csr_matrix(A),b,np.inf),options=dict(time_limit=15.,mip_rel_gap=0.))
            if result.x is not None:x=np.rint(result.x).astype(np.int64)
            else:x=np.ones(m,np.int64)
            status=int(result.status)
            lower=float(getattr(result,'mip_dual_bound',None) or must.sum())
        else: status=0; lower=int(must.sum())
        t3=time.perf_counter()
        removable=V*(1-x)
        damage=np.sort(removable,axis=1)[:,-2:].sum(axis=1) if cap else removable.sum(axis=1)
        assert (damage<F).all()
        yield dict(tag=tag,cap=cap,raw=len(raw),m=m,n=n,eligible=len(c['pairs']),vulnerable=len(V),forced=must.sum(),
                   edges=len(i),status=status,lb=lower,ub=x.sum(),compile=t1-t0,solve=t3-t2,
                   anchors='|'.join(d.iloc[:,1].to_numpy()[x==1]))
if __name__=='__main__':
    out=[]
    for tag,offset in [('bbh',6),('mmlu',4),('openllm',3)]:
        for a in run(tag,offset):
            print({k:v for k,v in a.items() if k!='anchors'},flush=True);out.append(a)
    pd.DataFrame(out).to_csv('results/large.csv',index=False)
