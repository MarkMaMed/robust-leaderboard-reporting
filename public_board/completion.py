"""Counterfactual rank completions of a partially displayed public leaderboard."""
from pathlib import Path
from itertools import combinations
import json
import pandas as pd
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
arc=pd.read_csv(HERE/'arc_vcc_2025_generalist_published_25.csv').sort_values('official_placement')
paper=pd.read_csv(HERE/'lingshu_cell_arxiv_v1_table_b1_26.csv')
cols=list(arc.columns[2:])
sign=np.array([-1,-1,1,-1,-1,-1,-1],int)
names=arc.team.tolist()
pub=paper.assign(team=paper.team.replace({'BM_xTVCBM':'BM_xTVC','Xcompass':'XCompas'})).set_index('team').loc[['Lingshu-Cell',*names]]
def rank(Z):
    return rankdata(Z,axis=0,method='min').astype(int)
def orders(mode):
    B=pub[cols].to_numpy()*sign
    assert np.array_equal(rank(B),pub[[k+'_rank' for k in cols]])
    assert np.max(np.abs(rank(B).mean(1)-pub.reported_average_rank))<0.05
    if mode=='table':return B
    V=arc[cols].to_numpy()*sign
    assert np.isnan(V).sum()==6 and np.isnan(V[:,3]).sum()==6
    if mode=='last':
        V[np.isnan(V)]=2.
    elif mode=='zero':
        V[np.isnan(V)]=0.
    else:raise ValueError(mode)
    assert (np.abs(V-B[0])>0.0005).all()
    return np.vstack([B[:1],V])
def solve(mode,flex):
    # One distinguished unseen row lies at the candidate's cut in four columns, last in the rest.
    Z=orders(mode)
    old=Z[1:]; base=rank(old)
    incumbent=rank(Z)[1:];new=rank(Z)[0]
    slots=[];contrib=[]
    for j,col in enumerate(old.T):
        for i,z in enumerate(sorted(set(Z[:,j]))):
            slots.append((j,i))
            contrib.append((Z[:,j]>=z).astype(int))
        slots.append((j,i+1));contrib.append(np.zeros(len(Z),dtype=int))
    U=np.array(contrib).T
    T=(Z[1:,flex]>Z[0,flex]).sum(1)
    v=base.sum(1)+T
    w=incumbent.sum(1)+T-new.sum()
    A=np.array([[int(a==j) for a,i in slots] for j in range(7)])
    E=np.vstack([A,U[1]-U[0]])
    eq=np.r_[[24]*7,2-w[0]]
    L=np.vstack([np.diff(U[1:],axis=0),U[1:]-U[0]])
    lo=np.r_[1-np.diff(v),2-w]
    res=milp(U.sum(0).astype(float),integrality=np.ones(len(slots)),bounds=Bounds(0,24),
             constraints=[LinearConstraint(E,eq,eq),LinearConstraint(L,lo,np.inf)],options={'time_limit':5})
    if res.x is None:return
    count=np.rint(res.x).astype(int)
    assert np.all(E@count==eq) and np.all(L@count>=lo) and min(count)>=0
    # Each column contains known tied score groups and free hidden slots.
    # Use low rank numbers for hidden entries with large cumulative ranks.
    x=np.zeros((51,7),int)
    for j in range(7):
        vals=sorted(set(Z[:,j])); pos=1;rest=[]
        for i in range(len(vals)+1):
            c=count[slots.index((j,i))]
            rest+=list(range(pos,pos+c));pos+=c
            if i==len(vals):break
            k=np.flatnonzero(Z[:,j]==vals[i])
            x[k,j]=pos;pos+=len(k)
            if 0 in k and j in flex:
                assert len(k)==1
                x[26,j]=pos;pos+=1
        if j not in flex:
            x[26,j]=pos;pos+=1
        perm=np.argsort(-x[27:].sum(1),kind='stable')
        x[27+perm,j]=rest
        assert pos==52
    y=x.copy()
    for j in flex:
        y[0,j],y[26,j]=x[26,j],x[0,j]
    if np.min(rank(x[1:]).sum(1)[25:])<=rank(x[1:]).sum(1)[24]:return
    return x,y
if __name__=='__main__':
    for mode in ['zero','last','table']:
        for flex in combinations(range(7),4):
            pair=solve(mode,list(flex))
            if pair is None:continue
            x,y=pair
            a=rank(x[1:]).sum(1)
            print(mode,flex,a[:25],min(a[25:]),x.sum(1)[:6],y.sum(1)[:6],min(x.sum(1)[26:]),flush=True)
            assert np.array_equal(rank(x[1:]),rank(y[1:]))
            assert np.all(np.diff(a[:25])>=1) and min(a[25:])>a[24]
            assert (x.sum(1)[1:]-x.sum(1)[0]).min()==2 and y.sum(1)[1]-y.sum(1)[0]==-2
            Path(HERE/f'completion_{mode}.json').write_text(json.dumps(dict(mode=mode,flex=flex,names=names,x=x.tolist(),y=y.tolist()),indent=1))
            break
        else:print('NO',mode)
