"""An extra competition ranking over the within-case mean ranks, fixed uniform weights."""
import numpy as np, pandas as pd
from scipy.stats import rankdata
from data import wei
from itertools import combinations
def totals(R):
    rr=rankdata(R,axis=-1,method='min').sum(1)
    return rankdata(rr,axis=-1,method='min').sum(0)
def one(tag,R,names,meta):
    assert np.isfinite(R).all()
    n,g,m=R.shape
    F=totals(R);X=F[None,:]-F[:,None]
    eligible=4*X>=n
    archive=pd.read_csv('inputs/'+tag.replace('_100','_performance_top100').replace('_5000','_performance_top5000')+'.csv')
    group=[archive.DataSet,archive.op]
    comp=archive.filter(regex='^Rank_').sum(axis=1).groupby(group).rank(method='min')
    downstream=archive.Rank.groupby(group).rank(method='min')
    wrong=comp.ne(archive.Rank)
    overflow=archive.Rank>archive.method.groupby(group).transform('size')
    assert wrong.equals(overflow) and wrong.sum()==meta['rank_diff']
    assert (downstream==comp).all()
    ans=dict(tag=tag,overflow=int(overflow.sum()),ordinal_diff=int((downstream!=comp).sum()),match=not bool(meta['rank_diff']),diff=meta['rank_diff'],eligible=eligible.sum())
    lost=np.zeros((m,m),bool)
    for d in (1,2):
        for S in combinations(range(m),d):
            keep=np.delete(np.arange(m),S)
            H=totals(R[:,:,keep])
            lost[np.ix_(keep,keep)] |= H[None,:]<=H[:,None]
        ans['lost'+str(d)]=int((eligible&lost).sum())
    return ans
if __name__=='__main__':
    df=pd.DataFrame([one(t,R,names,meta) for t,R,names,cols,ds,meta in wei()])
    print(df.to_string(index=False));print(df.groupby('match').sum(numeric_only=True))
    df.to_csv('results/downstream.csv',index=False)
