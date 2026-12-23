"""Aggregate losses and reference requirements at fixed correction capacity."""
import json, pandas as pd, numpy as np
from core import masks
def compute(r,all_changes):
    raw=json.load(open('results/'+r.tag+'.json'));names=raw['names']
    m=len(names);B=masks(m)
    scenarios=[e for e in all_changes if e['tag']==r.tag and e['space']==r.space and e['d']<=r.d]
    # Distinct directions form bit positions. A union counts a comparison only once.
    directions=sorted(set(tuple(p) for e in scenarios for p in e['directions']))
    T=[0]*(1<<m)
    I=np.zeros(1<<m,dtype='int32');J=I.copy()
    for e in scenarios:
        k=sum(1<<names.index(name) for name in e['drop'].split('|'))
        T[k]=sum(1<<directions.index(tuple(p)) for p in e['directions'])
        I[k]=e['individual'];J[k]=e['joint']
        assert T[k].bit_count()==I[k]
    for b in range(m):
        for k in range(1<<m):
            if k>>b&1:
                j=k^(1<<b)
                T[k]|=T[j];I[k]=max(I[k],I[j]);J[k]=max(J[k],J[j])
    U=np.array([t.bit_count() for t in T[::-1]])
    I=I[::-1];J=J[::-1]
    assert np.all((J<=I)&(I<=U)) and np.array_equal(U==0,J==0)
    assert (U[0],I[0],J[0])==(r.any,r.shared_roster,r.shared_both)
    n=B.sum(1);half=np.where(n==m//2)[0]
    i=half[I[half]==min(I[half])]
    j=half[J[half]==min(J[half])]
    u=half[U[half]==min(U[half])]
    assert J[j[0]]==r.joint_opt and min(U[j])-min(U[u])==r.loss
    def labels(k):return '|'.join(x for b,x in enumerate(names) if k>>b&1)
    row=dict(tag=r.tag,space=r.space,d=r.d,U=U[0],I=I[0],J=J[0],half_U=U[u[0]],half_I=I[i[0]],half_J=J[j[0]],
        I_at_U=I[u[0]],J_at_I=J[i[0]],minJ_at_I=min(J[i]),maxJ_at_I=max(J[i]),minI_at_J=min(I[j]),maxI_at_J=max(I[j]),
        minU_at_I=min(U[i]),minU_at_J=min(U[j]),can_both=int(len(np.intersect1d(i,j))>0),
        Janchors=labels(j[U[j].argmin()]),Ianchors=labels(i[U[i].argmin()]),Uanchors=labels(u[0]))
    for limit in (0,1,2,3,5):
        for key,x in [('U',U),('I',I),('J',J)]:
            row[key+str(limit)]=min(n[x<=limit])
    return row
if __name__=='__main__':
    changes=json.load(open('results/joint.json'))
    rows=[compute(r,changes) for r in pd.read_csv('results/shared.csv').itertuples()]
    df=pd.DataFrame(rows)
    df.to_csv('results/limits.csv',index=False)
    print(df.groupby(['space','d']).sum(numeric_only=True).T.to_string())
