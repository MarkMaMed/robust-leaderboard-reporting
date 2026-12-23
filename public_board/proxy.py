"""Completion sensitivity using the public Final table as an explicit proxy only."""
from completion import *
def build(mode,version,groups):
    Z=orders(mode)
    proxy=pd.read_csv(HERE/'final50.csv')
    if version=='final':
        Z[1:,:3]=proxy.query('shown>0').sort_values('shown')[cols[:3]].to_numpy()*sign[:3]
    hidden=proxy.query('shown==0')[cols[:3]].to_numpy()*sign[:3]
    V=np.vstack([Z[:,:3],hidden])
    X=np.zeros((51,7),int)
    X[:,:3]=rank(V)
    # Restrict the unknown permutations to leave a free adjacent row for
    # the new comparison in each of the four non-Final criteria.
    ids=26+np.argsort(-X[26:,:3].sum(1),kind='stable')
    K=1+max(groups)
    Q=Z[:,3:]
    a=rank(Q[1:]).sum(1)+rank(V[1:])[:25].sum(1)
    b=rank(Q).sum(1)+X[:26].sum(1)
    extra=(Q>Q[0]).sum(1)
    a+=extra[1:]; b+=extra
    slots=[];contrib=[]
    for j in range(4):
        for i,z in enumerate(sorted(set(Q[:,j]))):
            slots.append((j,i));contrib.append((Q[:,j]>=z).astype(int))
        slots.append((j,i+1));contrib.append(np.zeros(len(Z),dtype=int))
    U=np.array(contrib).T
    A=np.array([[int(a==j) for a,i in slots] for j in range(4)])
    E=np.vstack([A,U[1]-U[0]])
    eq=np.r_[[25-K]*4,2+b[0]-b[1]]
    L=np.vstack([np.diff(U[1:],axis=0),U[1:]-U[0]])
    lo=np.r_[1-np.diff(a),2+b[0]-b[1:]]
    res=milp(U.sum(0).astype(float),integrality=np.ones(len(slots)),bounds=Bounds(0,25-K),
             constraints=[LinearConstraint(E,eq,eq),LinearConstraint(L,lo,np.inf)],options={'time_limit':10})
    if res.x is None:return
    count=np.rint(res.x).astype(int)
    assert np.all(E@count==eq) and np.all(L@count>=lo) and min(count)>=0
    for j in range(4):
        vals=sorted(set(Q[:,j]));pos=1;rest=[]
        t=ids[groups[j]]
        for i in range(len(vals)+1):
            c=count[slots.index((j,i))]
            rest+=list(range(pos,pos+c));pos+=c
            if i==len(vals):break
            keep=np.flatnonzero(Q[:,j]==vals[i])
            X[keep,j+3]=pos;pos+=len(keep)
            if 0 in keep:
                assert len(keep)==1
                X[t,j+3]=pos;pos+=1
        for h in ids[:K]:
            if h!=t:X[h,j+3]=pos;pos+=1
        perm=ids[K:][np.argsort(-X[ids[K:]].sum(1),kind='stable')]
        X[perm,j+3]=rest
        assert pos==52
    Y=X.copy()
    for j in range(4):
        k=3+j;t=ids[groups[j]]
        Y[0,k],Y[t,k]=X[t,k],X[0,k]
    old=rank(X[1:]).sum(1)
    if min(old[25:])<=old[24]:return
    assert np.array_equal(rank(X[1:]),rank(Y[1:]))
    assert np.all(np.diff(old[:25])>=1) and min(old[25:])>old[24]
    for R in [X,Y]:
        assert np.array_equal(rank(R),R)
        assert np.array_equal(rank(R[:26]),rank(Z))
        assert np.array_equal(rank(V),R[:,:3])
    assert (X.sum(1)[1:]-X.sum(1)[0]).min()==2 and Y.sum(1)[1]-Y.sum(1)[0]==-2
    return X,Y
if __name__=='__main__':
    for mode in ['zero','last']:
        for version in ['hybrid','final']:
            for assignment in [[0,0,0,0],[0,1,0,1],[0,0,1,1],[0,1,2,3]]:
                pair=build(mode,version,assignment)
                if pair is None:continue
                X,Y=pair
                a=rank(X[1:]).sum(1)
                print(mode,version,assignment,(a[0],a[24],min(a[25:])),X.sum(1)[:5],Y.sum(1)[:5],flush=True)
                (HERE/f'proxy_{version}_{mode}.json').write_text(json.dumps(dict(mode=mode,version=version,groups=assignment,x=X.tolist(),y=Y.tolist()),indent=1))
                break
            else:print("no pair",mode,version)
