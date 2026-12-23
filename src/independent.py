"""Cross-check using the opposite halfspace, no call to certificate routine."""
from itertools import chain,permutations,combinations
import json,numpy as np,pandas as pd
from scipy.stats import rankdata
from data import wei,external
def opposite(R):
    # Enumerate subrosters; maximize full gap on retained gap <= 0.
    n,g,m=R.shape
    B=np.unpackbits(np.arange(2**m,dtype='>u4').view('uint8')).reshape(-1,32)[:,-m:][:,::-1].astype(np.int64)
    count=np.zeros(len(B),dtype=np.int32)
    bad=np.zeros(len(B),dtype=bool); fails=[]
    F=rankdata(R,axis=2,method='min').sum(0).astype(np.int64)
    # Count each method's removal effect by constructing leave-one-out ranks
    drop=[]
    for i in range(m):
        rr=R.astype(float);rr[:,:,i]=np.inf
        l=F-rankdata(rr,axis=2,method='min').sum(0)
        l[:,i]=0;drop.append(l)
    M=F[None,:,:]-((1-B)@np.stack(drop).reshape(m,-1)).reshape(-1,g,m)
    for a,b in permutations(range(m),2):
        P=4*(F[:,b]-F[:,a])-n
        if max(P)<0: continue
        idx=np.flatnonzero((B[:,a]==1)&(B[:,b]==1))
        H=M[idx,:,b]-M[idx,:,a]
        failure=((H<=0)&(P>=0)).any(1)
        for i,j in permutations(range(g),2):
            if P[j]<0 or P[i]>=0:continue
            failure|=(H[:,i]<0)&(H[:,j]>0)&(P[i]*H[:,j]>=P[j]*H[:,i])
        bad[idx[failure]]=True
        if failure.any():
            fails.append((a,b))
            broken=np.zeros(len(B),dtype=bool)
            broken[idx[failure]]=True
            for j in range(m):
                v=broken.reshape(-1,2,1<<j)
                v[:,0]|=v[:,1]
            count+=broken
    return B,bad,fails,count

def verify(tag,R,names,cols,ds,meta):
    B,bad,fails,count=opposite(R)
    from selective import losses
    from core import cert,matrix
    assert np.array_equal(count,losses(cert(matrix(R),len(R)),B))
    z=np.load('results/'+tag+'.npz')
    raw=json.load(open('results/'+tag+'.json'))
    assert np.array_equal(~bad,z['good'])
    assert not bad[((1-B)@z['X'])==0].any()
    assert {(names[i],names[j]) for i,j in fails}=={(w['a'],w['b']) for w in raw['witnesses']}
    for w in raw['witnesses']:
        v=np.array(w['weight'])
        for rem,k in [([],'before'),(w['drop'],'after')]:
            keep=[j for j,x in enumerate(names) if x not in rem]
            a,b=[keep.index(names.index(w[x])) for x in ['a','b']]
            # Only rank two queried methods against all survivors
            r1=(R[:,:,keep]<R[:,:,keep[a],None]).sum((0,2))
            r2=(R[:,:,keep]<R[:,:,keep[b],None]).sum((0,2))
            gap=(r2-r1)@v
            den=len(R)*v.sum()
            assert (gap*4>=den if k=='before' else gap<=0) and abs(gap/den-w[k])<1e-13
    print(tag,len(B),len(fails),int(bad.sum()),flush=True)
    return [dict(tag=tag,size=j,total=int((B.sum(1)==j).sum()),fail=int(bad[B.sum(1)==j].sum())) for j in range(2,len(names)+1)]
if __name__=='__main__':
 out=[]
 for a in chain(wei(),external()):out.extend(verify(*a))
 pd.DataFrame(out).to_csv('results/subrosters.csv',index=False)
