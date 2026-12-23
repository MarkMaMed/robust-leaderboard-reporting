"""Post-hoc budgeted selective reporting. Each credited direction is separately valid for every qualifying weight."""
from core import *
import pandas as pd,json
from pathlib import Path
def losses(c,B):
    # Count a direction (a,b) once even if many inequalities fail.
    cost=np.zeros(len(B),dtype='int32')
    last=0
    while last<len(c['r']):
        end=last+1
        while end<len(c['r']) and c['meta'][last][:2]==c['meta'][end][:2]:end+=1
        cost+=(B@c['V'][last:end].T<c['r'][last:end]).any(1)
        last=end
    return cost
def analyze(tag,space,transfer):
 raw=json.load(open('results/'+tag+'.json'))
 C=np.load('results/'+tag+'.npz')['C']
 m=C.shape[1];B=masks(m);sz=B.sum(1)
 c=cert(C,raw['summary']['n'],space)
 cost=losses(c,B);N=len(c['pairs'])
 assert np.array_equal(cost==0,optimize(c,B)[-1])
 rank=np.argsort(C.sum((0,2)),kind='stable')
 top=np.argsort(rank)
 g=0; rows=[]
 names=raw['names']
 def labels(k):return '|'.join(n for n,x in zip(names,B[k]) if x)
 for k in range(m+1):
    ix=np.flatnonzero(sz==k)
    if k:
        plus=[g+(1<<j) for j in range(m) if not B[g,j]]
        g=plus[np.argmin(cost[plus])]
    opt=ix[np.argmin(cost[ix])]
    t=int(np.sum(2**rank[:k]))
    assert not fail(c,B[opt]) if cost[opt]==0 else len(fail(c,B[opt]))==cost[opt]
    rows.append(dict(tag=tag,space=space,k=k,m=m,N=N,optimal=N-cost[opt],top=N-cost[t],random=N-cost[ix].mean(),
       greedy=N-cost[g],opt_set=labels(opt),greedy_set=labels(g),n_opt=(cost[ix]==cost[opt]).sum()))
    if k==m//2:
        transfer[tag,space]=(names,ix[cost[ix]==cost[opt]],cost,N)
 return rows
if __name__=='__main__':
 out=[];transfer={};bt=[]
 for tag in pd.read_csv('results/audit.csv').tag:
    for space in ['uniform','near','simplex']:
        out+=analyze(tag,space,transfer)
 for (tag,space),(names,ix,cost,n) in transfer.items():
    if not tag.endswith('_100'):continue
    names2,jx,other,N=transfer[tag[:-3]+'5000',space]
    if names!=names2:
        print("omitted transfer",tag,space,set(names)^set(names2));continue
    bt.append(dict(source=tag,space=space,N=N,optimal=N-other[jx[0]],first=N-other[ix[0]],
         min=N-other[ix].max(),max=N-other[ix].min(),mean=N-other[ix].mean()))
 pd.DataFrame(out).to_csv('results/coverage.csv',index=False)
 pd.DataFrame(bt).to_csv('results/transfer.csv',index=False)
