from core import *
import json,pandas as pd
from data import wei
from pathlib import Path
from scipy.optimize import linprog

def departure(R,names):
 # Min lambda s.t. w=(1-lambda)u+lambda*v for a single model removal.
 n,g,m=R.shape
 C=matrix(R)
 c=cert(C,n)
 events={}
 for a,b,w,z,r in c['meta']:
    for k in np.flatnonzero(z>=z.sum()):
        if k in (a,b) or (a,b,k) in events:continue
        D=C[:,b]-C[:,a]; p=D.sum(1)/n; h=p-D[:,k]/n
        res=linprog(np.r_[np.zeros(g),-1],A_ub=np.r_[np.c_[-np.eye(g),np.ones(g)/g],
             np.r_[-p,0][None],np.r_[h,0][None]],b_ub=np.r_[np.zeros(g),-.25,0],
             A_eq=np.r_[np.ones(g),0][None],b_eq=[1],bounds=(0,1),method='highs')
        assert res.success and res.x[:-1]@h<=1e-8 and res.x[:-1]@p>=.25-1e-8
        events[a,b,k]=dict(a=names[a],b=names[b],drop=names[k],departure=1-res.x[-1],
                           weights=res.x[:-1].tolist(),before=res.x[:-1]@p,after=res.x[:-1]@h)
 return sorted(events.values(),key=lambda r:r['departure'])

def realism(tag,R):
 n,g,m=R.shape
 S=matrix(R)
 rng=np.random.default_rng(7044)
 N=4096
 rows=[]
 I,J=np.where(~np.eye(m,dtype=bool))
 K=np.arange(m)
 valid=(I[:,None]!=K)&(J[:,None]!=K)
 Y=S.sum(2);p=Y[:,J]-Y[:,I]
 for family in ['uniform','near','simplex']:
    w=rng.dirichlet(np.ones(g),size=N)
    if family=='near':w=.25*w+.75/g
    if family=='uniform':w[:]=1/g
    gap=(w@p)/n
    for t in [.1,.25,.5]:
        eligible=(gap>=t-1e-12)
        anybad=np.zeros_like(eligible)
        loss=0;strict=0
        for k in K:
            after=gap-w@(S[:,J,k]-S[:,I,k])/n
            bad=(after<1e-12)&eligible&valid[:,k]
            anybad|=bad
            loss+=bad.sum();strict+=(bad&(after< -1e-12)).sum()
        bydraw=anybad.sum(1)>0
        rows.append(dict(tag=tag,family=family,t=t,draws=N,any=int(bydraw.sum()),pairdraws=eligible.sum(),losspairdraws=anybad.sum(),
                         eligible=eligible.sum()*(m-2),lost=loss,strict=strict))
 # Deliberate contrast, deletion of 20% cases vs 1 method under uniform weights
 r=(R[:,:,:,None]>R[:,:,None,:]).sum((1,3))
 ind=rng.random((N,n)).argsort(1)[:,:int(np.floor(.2*n))]
 new=Y.sum(0)-r[ind].sum(1)
 for t in [.1,.25,.5]:
    q=p.sum(0)/(n*g)>=t
    loss=((new[:,J]-new[:,I])<=0)&q
    rows.append(dict(tag=tag,family='cases',t=t,draws=N,any=(loss.sum(1)>0).sum(),
               eligible=N*q.sum(),lost=loss.sum(),strict=((new[:,J]<new[:,I])&q).sum()))
 return rows
if __name__=='__main__':
 out=[]; dep=[]
 for tag,R,names,cols,ds,meta in wei():
    ev=departure(R,names)
    dep.extend([dict(tag=tag,**r) for r in ev])
    print(tag,len(ev),ev[0] if ev else None,flush=True)
    out.extend(realism(tag,R))
 pd.DataFrame(out).to_csv('results/practice.csv',index=False)
 pd.DataFrame(dep).to_csv('results/departure.csv',index=False)
