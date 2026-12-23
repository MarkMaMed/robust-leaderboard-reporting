"""One mandatory model may be revoked, on top of arbitrary ordinary departures."""
import pandas as pd, numpy as np,json
from core import cert,masks
from selective import losses
def run(tag,space):
 d=json.load(open('results/'+tag+'.json'))
 C=np.load('results/'+tag+'.npz')['C'];n=d['summary']['n']
 m=C.shape[1];B=masks(m)
 c=cert(C,n,space);N=len(c['pairs'])
 k=m//2
 sizes=B.sum(1)
 rank=np.argsort(C.sum((0,2)),kind='stable')
 top=int(np.sum(2**rank[:k]))
 base=N-losses(c,B)
 safe=np.full(len(B),N)
 present=np.zeros(len(B),np.int32)
 last=0
 while last<len(c['r']):
    end=last+1
    while end<len(c['r']) and c['meta'][last][:2]==c['meta'][end][:2]:end+=1
    miss=np.zeros(len(B),bool)
    for v,r in zip(c['V'][last:end],c['r'][last:end]):
        miss |= B@v-(B*v).max(1)<r
    safe-=miss
    last=end
 def greedy(counts,cur=0):
    for _ in range(k-cur.bit_count()):
        ids=[cur+(1<<j) for j in range(m) if not B[cur,j]]
        cur=ids[np.argmax(counts[ids])]
    return cur
 half=np.flatnonzero(sizes==k)
 opt=half[np.argmax(safe[half])]
 old=half[np.argmax(base[half])]
 # Independent all single decommitments of every policy via Boolean OR.
 check=np.full(len(B),N)
 idx=np.arange(len(B))
 for p in set(x[:2] for x in c['meta']):
    I=[j for j,x in enumerate(c['meta']) if x[:2]==p]
    bad=(B@c['V'][I].T<c['r'][I]).any(1)
    fail=bad.copy()
    for j in range(m):fail |= bad[idx&~(1<<j)]
    check-=fail
 assert np.array_equal(check,safe)
 starts=[greedy(safe,1<<j) for j in range(m)]
 best_seed=max(starts,key=lambda u:safe[u])
 pairseed=max((greedy(safe,(1<<i)|(1<<j)) for i in range(m) for j in range(i+1,m)),key=lambda u:safe[u])
 assert safe[opt]>=safe[pairseed]>=safe[best_seed]>=safe[greedy(safe)]
 old_ties=half[base[half]==base[old]]
 return dict(multistart=safe[best_seed],pair_start=safe[pairseed],old_min=safe[old_ties].min(),old_max=safe[old_ties].max(),tag=tag,space=space,eligible=N,old=base[old],old_robust=safe[old],optimal=safe[opt],nominal=base[opt],top=safe[top],greedy=safe[greedy(safe)],random=np.mean(safe[half]),all_robust=safe[-1],min_cost=min(sizes[safe==safe[-1]]))
if __name__=='__main__':
 df=pd.DataFrame([run(tag,space) for tag in pd.read_csv('results/audit.csv').tag if not tag.startswith('ae_') for space in ['uniform','near','simplex']])
 df.to_csv('results/revoke.csv',index=False)
 print(df.groupby('space').sum(numeric_only=True).to_string())
