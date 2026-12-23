"""Link three archived score files, measure convention changes and transfer across suffix blocks."""
from pathlib import Path
import json
from itertools import combinations, permutations
from fractions import Fraction
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from core import matrix, vertices, masks, domain
from joint import depth

def cases():
    raw=pd.concat(pd.read_csv(p) for p in sorted(Path('inputs/replication').glob('all_dataset_genetic_seed*.csv')))
    raw=raw[raw.metric=='pearson_distance'].copy()
    raw['op']=raw.perturb.astype(str)+'_'+raw.seed.astype(str)
    raw['method']=raw.method.replace({'bioLord':'biolord'})
    for size in (100,5000):
        inp=[]
        for f in sorted(Path('inputs').glob(f'genetic*top{size}.csv')):
            inp.append(pd.read_csv(f).assign(tag=f.stem.replace('_performance_top','_')))
        table=pd.concat(inp).query("method!='CPA'")
        x=table.merge(raw[raw.DEG==size],on=['DataSet','op','method'],how='outer',indicator=True,validate='one_to_one')
        absent=x._merge=='left_only'
        assert not any(x._merge=='right_only') and absent.sum()==1811
        assert set(x[absent].method)=={'scFoundation'} and (x[absent].cor==0).all()
        assert x[~absent].performance.notna().all()
        assert np.allclose(x[~absent].cor.clip(lower=0),x[~absent].performance,rtol=0,atol=1e-12)
        for tag,t in x.groupby('tag'):
            t=t.sort_values(['DataSet','op','method'])
            names=sorted(t.method.unique())
            m=len(names)
            assert t.groupby(['DataSet','op']).size().eq(m).all()
            assert (t.method.to_numpy().reshape(-1,m)==names).all()
            R=t.filter(regex='^Rank_').to_numpy(np.int64).reshape(-1,m,len(t.filter(regex='^Rank_').columns)).transpose(0,2,1)
            assert t.filter(regex='^Rank_').columns[0]=='Rank_pcc'
            clipped=t.performance.fillna(0).to_numpy().reshape(-1,m)
            orig=t.cor.to_numpy().reshape(-1,m)
            # Use archived competition ranks for all ties in the retained positive part.
            pos=orig>0
            assert (pos==(clipped>0)).all()
            S=R.copy()
            # R still has holes from CPA removal. Rerank before coalescing the nonpositive tail.
            S[:,0]=np.where(pos,rankdata(R[:,0],axis=1,method='min'),pos.sum(1)[:,None]+1)
            assert (S[:,0]==rankdata(-clipped,axis=1,method='min')).all()
            idx=t.op.to_numpy()[::m]
            group=np.array([int(i.rsplit('_',1)[-1]) for i in idx])
            assert set(group)=={1,2,3}
            complete=t.performance.notna().to_numpy().reshape(-1,m).all(axis=1)
            yield tag,R,S,names,group,complete,dict(matched=int(t.performance.notna().sum()),missing=int(t.performance.isna().sum()),negative=int((orig<0).sum()))

def changes(tag,C,A,n,names,space,log):
    if 8*16*len(C)**2*int(n)**2*len(names)**2*5>=2**62:raise OverflowError("Rank projection bound")
    old=C.sum(2);new=A.sum(2)
    count=ties=opposite=0
    for a,b in permutations(range(len(names)),2):
        xs=list(vertices(C[:,b]-C[:,a],n,space,Fraction(1,4)))
        if not xs:continue
        count+=1
        w=min(xs,key=lambda u:Fraction(int(u@(new[:,b]-new[:,a])),int(u.sum())))
        after=int(w@(new[:,b]-new[:,a]))
        if after<=0:
            before=int(w@(old[:,b]-old[:,a]))
            den=int(n*w.sum())
            assert 4*before>=den
            log.append(dict(tag=tag,space=space,first=names[a],second=names[b],w=w.tolist(),
                            before=str(Fraction(before,den)),after=str(Fraction(after,den))))
            opposite+=int(after<0);ties+=int(after==0)
    return dict(eligible=count,opposite=opposite,tie_only=ties)

def policy(tag,R,names,space):
    C=matrix(R); m=len(names)
    ix=np.flatnonzero(masks(m).sum(1)==m//2)
    worst=np.zeros(len(ix),dtype=int)
    cases=[]
    for d in (1,2):
        for D in combinations(range(m),d):
            event=depth(R,names,D,space,tag,C)
            key=sum(1<<i for i in D)
            worst=np.maximum(worst,((ix&key)==0)*event['joint'])
            cases.append(event)
    return ix,worst,cases

if __name__=='__main__':
    rows=[];splits=[];log=[];events=[];complete_rows=[]
    for tag,R,S,names,group,complete,meta in cases():
        for space in ['uniform','near','simplex']:
            comparison=changes(tag,matrix(R),matrix(S),len(R),names,space,log)
            rows.append(dict(tag=tag,space=space,**meta,**comparison))
            c=changes(tag,matrix(R[complete]),matrix(S[complete]),sum(complete),names,space,[])
            assert c['opposite']==0
            complete_rows.append(dict(tag=tag,space=space,n=int(sum(complete)),**c))
            if space=='uniform':continue
            sets={}
            for k in (1,2,3):
                ix,worst,items=policy(tag+'_'+str(k),R[group==k],names,space)
                sets[k]=worst;events+=items
            for a,b in permutations([1,2,3],2):
                from_best=sets[a]==sets[a].min()
                x=sets[b][from_best]
                splits.append(dict(tag=tag,space=space,train=a,test=b,ntrain=sum(group==a),ntest=sum(group==b),
                                   training_value=sets[a].min(),count_opt=from_best.sum(),mask=ix[from_best][0],
                                   test_best=sets[b].min(),test_transfer=x[0],test_min=x.min(),test_max=x.max(),
                                   disjoint=int(x.min()>sets[b].min())))
        print(tag,meta,flush=True)
    r=pd.DataFrame(rows);s=pd.DataFrame(splits)
    pd.DataFrame(complete_rows).to_csv('results/complete_linkage.csv',index=False)
    r.to_csv('results/linked.csv',index=False)
    s.to_csv('results/block.csv',index=False)
    Path('results/link_witnesses.json').write_text(json.dumps(log,indent=1))
    Path('results/block_events.json').write_text(json.dumps(events))
    print(r.groupby('space').sum(numeric_only=True).to_string())
    print(s.groupby('space').sum(numeric_only=True).to_string())
