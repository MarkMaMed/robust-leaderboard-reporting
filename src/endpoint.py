"""Separate conditional, guaranteed-present and limited-withdrawal objectives."""
from core import *
from selective import losses
import pandas as pd,json
def run(tag):
    d=json.load(open('results/'+tag+'.json'));m=d['summary']['m'];n=d['summary']['n']
    C=np.load('results/'+tag+'.npz')['C']
    B=masks(m);ix=np.flatnonzero(B.sum(1)==m//2)
    X=B[ix]
    c=cert(C,n);N=len(c['pairs'])
    cu=cert(C,n,'uniform')
    zero=np.zeros(m,int);f=fail(c,zero);fu=fail(cu,zero)
    axes=fail(cert(C,n,'axes'),zero)
    assert axes<=f and fu<=f
    mix=f-axes
    for a,b in mix:
        rec=next(x for x in c['meta'] if x[:2]==(a,b))
        _,_,w,z,rhs=rec
        assert np.count_nonzero(w)==2 and 4*z.sum()==n*w.sum()
    g=np.zeros(len(X),dtype=int);p=np.zeros(len(X),dtype=int);alive=np.zeros(len(X),dtype=int)
    for a,b in c['pairs']:
        rows=[j for j,meta in enumerate(c['meta']) if meta[0]==a and meta[1]==b]
        ok=(X@c['V'][rows].T>=c['r'][rows]).all(1)
        alive+=X[:,a]*X[:,b]
        g+=X[:,a]*X[:,b]*ok
        p+=ok
    assert np.array_equal(p,N-losses(c,X))
    top=np.argsort(np.argsort(C.sum((0,2)),kind='stable'))<m//2
    best=p.argmax();J=g.argmax()
    def labels(k):return [z for i,z in enumerate(d['names']) if X[k,i]]
    topix=int(np.flatnonzero((X==top).all(1))[0])
    lim=[set() for _ in range(5)]
    for a,b,w,z,r in c['meta']:
        v=z.copy();v[[a,b]]=0
        for bgt in range(1,6):
            if np.maximum(v,0)[np.argsort(-v)[:bgt]].sum()>=z.sum():lim[bgt-1].add((a,b))
    return dict(tag=tag,N=N,uniform_stable=len(cu['pairs'])-len(fu),new=len((set(cu['pairs'])-fu)&f),
       mix=len(mix),**{'d'+str(j+1):len(v) for j,v in enumerate(lim)},half=p[best],present_cond=g[best],
       min_cond=g[p==p.max()].min(),max_cond=g[p==p.max()].max(),best=g[J],eligible_best=alive[J],
       top=g[topix],random=g.mean(),cond_at_best=p[J],anchors=labels(J))
if __name__=='__main__':
 a=pd.DataFrame([run(t) for t in pd.read_csv('results/audit.csv').tag])
 a.to_csv('results/endpoint.csv',index=False)
 print(a.iloc[:12].sum(numeric_only=True).to_dict())
