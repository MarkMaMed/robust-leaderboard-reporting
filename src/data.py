from pathlib import Path
import numpy as np,pandas as pd
from core import matrix
def wei():
 for f in sorted(Path('inputs').glob('*_performance_top*.csv')):
    a=pd.read_csv(f)
    tag=f.stem.replace('_performance_top','_')
    cols=list(a.filter(regex='^Rank_').columns)
    key=['DataSet','op']
    assert not a.duplicated(key+['method']).any() and not a.isna().any().any()
    err=(a[cols].mean(axis=1)-a.ac_rank).abs().max()
    assert err<1e-10 and np.array_equal(a[cols].values,a.groupby(key)[cols].rank(method='min').values)
    diff=(a.groupby(key).ac_rank.rank(method='min')!=a.Rank).sum()
    k=a.method.nunique()
    d=a[a.groupby(key).method.transform('size')==k].sort_values(key+['method'])
    names=sorted(d.method.unique())
    R=d[cols].to_numpy(dtype=np.int64).reshape(-1,k,len(cols)).transpose(0,2,1)
    ds=d.DataSet.to_numpy()[::k]
    assert (d.method.to_numpy().reshape(-1,k)==names).all()
    meta=dict(tag=tag,rows=len(a),dropped=len(a)-len(d),err=err,rank_diff=int(diff))
    if tag.startswith('genetic'):
        assert len(d)==len(a), 'Revisit completeness after dropping CPA for future archives'
        idx=names.index('CPA')
        names.pop(idx)
        R=np.delete(R,idx,axis=2)
        C=matrix(R)
        before=R.sum((0,1))
        after=C.sum((0,2))+R.shape[0]*R.shape[1]
        meta.update(cpa_cases=len(R),rowchanges=int((R-1!=(R[:,:,:,None]>R[:,:,None,:]).sum(3)).sum()),
                    before=before.tolist(),after=after.tolist())
    yield tag,R,names,cols,ds,meta

def external():
 used=set()
 for f in ['perturbation_prediction','single_perturbation_prediction']:
    a=pd.read_excel('inputs/ae/'+f+'.xlsx',sheet_name='Panel A',engine='openpyxl')
    assert set(a.method.unique())&{'cpa','no_change'}==({'cpa','no_change'} if f=='perturbation_prediction' else set())
    a=a[(a.train=='test')&~a.method.isin(['cpa','no_change'])].copy()
    cols=['l2','r2','r2_delta']
    a.loc[:,['r2','r2_delta']]*=-1
    for name,s in a.groupby('dataset_name'):
        names=sorted(s.method.unique())
        s=s.sort_values(['seed','perturbation','method'])
        assert not s.duplicated(['seed','perturbation','method']).any()
        assert s.groupby(['seed','perturbation']).size().eq(len(names)).all()
        assert (s.method.to_numpy().reshape(-1,len(names))==names).all()
        R=s[cols].to_numpy().reshape(-1,len(names),3).transpose(0,2,1)
        assert name not in used
        used.add(name)
        yield 'ae_'+name,R,names,cols,None,{}
