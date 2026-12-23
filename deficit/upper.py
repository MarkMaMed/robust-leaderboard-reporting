"""Upper certificates for three losses at a 0.05 deficit across readers, with one admissible exit."""
from pathlib import Path
import sys,json,argparse,csv
from itertools import permutations
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from concurrent.futures import ProcessPoolExecutor
B=Path.cwd()
sys.path[:0]=[str(B),str(B/'blocks'),str(B/'reader_coverage')]
from menus.replay import loss_matrix
import run as blocks

def group(tag,method):
    meta=json.loads((B/'results'/(tag+'.json')).read_text())
    C=np.load(B/'results'/(tag+'.npz'))['C'].astype(np.int64)
    n=meta['summary']['n']
    g,m,_=C.shape
    x,y=np.array(list(permutations(range(m),2))).T
    oldall=C.sum(axis=2)
    qual=4*(oldall[:,y]-oldall[:,x]).T-n
    a,b=x[qual.max(axis=1)>=0],y[qual.max(axis=1)>=0]
    old=(oldall[:,b]-oldall[:,a]).T
    q=4*old-n
    Q=len(a)
    deltas=np.transpose(C[:,b,:]-C[:,a,:],(2,1,0))
    # A competitor may tie a different original method on each criterion.
    # When the reference exits use its recorded position relative to survivors.
    rng=np.random.default_rng(170123)
    def profiles():
        if method=='fixed':
            return np.tile(np.arange(m)[:,None],(1,g))
        X=np.vstack([np.tile(np.arange(m)[:,None],(1,g)),rng.integers(0,m,(8192,g))])
        return np.unique(X,axis=0)
    X=profiles()
    shifts=np.stack([deltas[X[:,j],:,j] for j in range(g)],axis=2)
    R={}
    for d in range(-1,m):
        post=old[None,:,:]+shifts-(deltas[d] if d>=0 else 0)
        post[:,(a==d)|(b==d),:]=1
        loss=loss_matrix(q,20*post+n)
        if method=="fixed" and d>=0:loss[d,:]=False
        for i in np.flatnonzero(loss.sum(axis=1)>2):
            key=np.packbits(loss[i]).tobytes()
            if key not in R:R[key]=(d,int(i))
    A=np.unpackbits(np.frombuffer(b''.join(R),dtype=np.uint8).reshape(len(R),-1),axis=1)[:,:Q] if R else np.zeros((0,Q))
    M=csr_matrix(A.astype(float))
    res=linprog(-np.ones(Q),A_ub=M,b_ub=np.full(len(R),3),bounds=[(0,1)]*Q,method='highs')
    assert res.success
    den=10**9
    z=np.rint(-res.ineqlin.marginals*den).astype(np.int64)
    assert min(z,default=0)>=0 and len(z)<10**6 and max(z,default=0)<10**11
    rem=np.maximum(0,den-z@A.astype(np.int64))
    cap=int((3*sum(map(int,z))+sum(map(int,rem)))//den)
    assert cap>=int(-res.fun-1e-5)
    cols=[]
    for (drop,i),mask,t in zip(R.values(),A,z):
        if not t:continue
        cols.append([drop,X[i].tolist(),np.flatnonzero(mask).tolist(),int(t)])
    return dict(view=tag,eligible=Q,bound=cap,den=den,groups=cols)

if __name__=='__main__':
    if not __debug__:raise RuntimeError()
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--method',default='change')
    args=p.parse_args()
    with ProcessPoolExecutor(4) as pool:
        data=list(pool.map(group,blocks.VIEWS,[args.method]*12))
    args.output.write_text(json.dumps(data,separators=(',',':'))+'\n')
    print([(r['view'],r['bound'],len(r['groups'])) for r in data])
    print(sum(r['bound'] for r in data))

