from core import *
from data import wei,external
import json,time,pandas as pd
from pathlib import Path

def run(tag,R,names,cols,meta):
 n,g,m=R.shape
 B=masks(m);C=matrix(R)
 s=time.perf_counter()
 c=cert(C,n)
 X,num,ok=optimize(c,B)
 t=time.perf_counter()
 check,good,pairs=brute(c,B)
 t1=time.perf_counter()
 assert np.array_equal(check,ok) and pairs==fail(c,np.zeros(m,dtype=int))
 sz=X.sum()
 def labels(x):return [names[i] for i in np.flatnonzero(x)]
 def score(c):
    x,_,_=optimize(c,B)
    return [int(x.sum()),len(fail(c,np.zeros(m,dtype=int))),len(c['pairs']),len(fail(q,x))]
 q=c
 stats={k:score(cert(C,n,k)) for k in ['axes','near','uniform']}
 for tau in [Fraction(1,10),Fraction(1,2),Fraction(1),Fraction(2)]:
    stats[str(tau)]=score(cert(C,n,tau=tau))
 forced=np.flatnonzero(B[ok].min(axis=0)).tolist()
 stats['mid']=score(cert(matrix(R,True),2*n))
 W=minimal_witnesses(c,n,names)
 top=np.zeros(m,dtype=int);top[np.argsort(C.sum((0,2)),kind='stable')[:sz]]=1
 A=greedy(c)
 assert not fail(c,A)
 out=dict(tag=tag,n=n,g=g,m=m,pairs=len(c['pairs']),fail=len(pairs),one=sum(x['d']==1 for x in W),
          strict=len({(a,b) for a,b,w,z,rhs in c['meta'] if rhs>1}),witness_strict=sum(x['after']<0 for x in W),forced=len(forced),opt=int(sz),ties=num,greedy=int(A.sum()),top_fail=len(fail(c,top)),
          random_ok=ok[B.sum(1)==sz].mean(),rows=len(c['r']),vertices=c['num'],
          total_bad=int((~good).sum()),t_cert=t-s,t_brute=t1-t)
 for key,items in stats.items():
    for suffix,val in zip(['','_fail','_total','_miss'],items):out[key+suffix]=val
 details=dict(summary=out,names=names,criteria=cols,forced=[names[x] for x in forced],anchor=labels(X),greedy=labels(A),top=labels(top),witnesses=W,meta=meta)
 Path('results/'+tag+'.json').write_text(json.dumps(details,indent=1))
 np.savez('results/'+tag+'.npz',C=C,V=c['V'],rhs=c['r'],X=X,feasible=ok,good=good)
 print(tag,n,m,len(pairs),len(c['pairs']),sz,num,out['one'],out['axes'],out['uniform'],out['near'],out['greedy'],out['top_fail'],flush=True)
 return out

if __name__=='__main__':
 from itertools import chain
 ans=[]
 for tag,R,names,cols,ds,meta in chain(wei(),external()):
    ans.append(run(tag,R,names,cols,meta))
 pd.DataFrame(ans).to_csv('results/audit.csv',index=False)
