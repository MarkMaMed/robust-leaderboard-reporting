"""Best paths across increasing anchor budgets. Independent transition algorithms and direct check."""
from selective import losses
from core import *
import pandas as pd,json
from time import perf_counter
INF=10**6
def step(d,m,level,mode,S):
    if mode=='distance':
        r=2*d
        for j in range(m):
            v=r.reshape(-1,2,2**j)
            # In-place relaxation valid, positive edge costs
            np.minimum(v[:,0],v[:,1]+1,out=v[:,0])
            np.minimum(v[:,1],v[:,0]+1,out=v[:,1])
        return np.minimum(INF,(r-1)//2)
    if mode=='intersection':
        r=d.copy()
        for j in range(m):
            v=r.reshape(-1,2,2**j)
            np.minimum(v[:,0],v[:,1],out=v[:,0])
        r+=np.maximum(level-1-S,0)
        for j in range(m):
            v=r.reshape(-1,2,2**j)
            np.minimum(v[:,1],v[:,0],out=v[:,1])
        return np.minimum(INF,r)
    raise ValueError(mode)
def evaluate(tol,B,deficit,K,mode):
    m=B.shape[1];S=B.sum(1)
    d=np.full(len(B),INF,dtype=np.int64);d[0]=0
    path=[d]
    for b in range(1,K+1):
        r=step(d,m,b,mode,S)
        keep=(S==b)&(deficit<=(0 if b==K else tol))
        d=np.where(keep,r,INF)
        if m<=7:
            # direct every admissible adjacent edge
            for y in np.flatnonzero(keep):
                assert d[y]==np.min(path[-1]+B@(1-B[y]))
        path.append(d)
    solution=[int(d.argmin())]
    for b in range(K,0,-1):
        y=solution[-1]
        prev=path[b-1]+B@(1-B[y])
        x=int(prev.argmin())
        assert prev[x]==path[b][y]
        solution.append(x)
    return int(d.min()),solution[::-1]
def solve(tag,space):
    z=np.load('results/'+tag+'.npz')
    names=json.load(open('results/'+tag+'.json'))['names']
    C=z['C'];n=int(df.loc[tag,'n']);m=len(names)
    c=cert(C,n,space);B=masks(m);S=B.sum(1)
    loss=losses(c,B)
    K=int(S[loss==0].min())
    best=np.array([loss[S==j].min() for j in range(m+1)])
    deficit=loss-best[S]
    rows=[]
    for tol in range(int(deficit.max())+1):
        a,path=evaluate(tol,B,deficit,K,'distance')
        other,_=evaluate(tol,B,deficit,K,'intersection')
        assert a==other
        rows.append(dict(tag=tag,space=space,k=K,slack=tol,released=a,sequence=path,
          protected=[int(len(c['pairs'])-loss[x]) for x in path],maxloss=int(deficit[path].max())))
        if a==0:break
    assert rows[-1]['released']==0
    return rows
if __name__=='__main__':
 df=pd.read_csv('results/audit.csv').set_index('tag')
 out=[]
 for tag in df.index:
    for space in ['simplex','near','uniform']:
        out.extend(solve(tag,space))
 pd.DataFrame(out).to_csv('results/paths.csv',index=False)
 print('validated',len(out),'path states')
