from core import *
from data import wei,external
import pandas as pd,json
from itertools import chain

def summarize(R,names):
 n,g,m=R.shape
 C=matrix(R)
 stats={}
 B=masks(m)
 for family in ('uniform','near','simplex'):
    c=cert(C,n,family)
    p=fail(c,np.zeros(m,dtype=int))
    broken=set(); add=set(); simple=set(); flips=set()
    for a,b in c['pairs']:
        D=C[:,b]-C[:,a]
        for w in vertices(D,n,family,Fraction(1,4)):
            z=w@D
            h=z[a]+z[b]
            # exact head-to-head and single arbitrary entrant
            if h<=0:simple.add((a,b))
            if h<0:flips.add((a,b))
            if z.sum()+z[b]<=0:add.add((a,b))
            broken.update((a,b,i) for i in range(m) if i not in (a,b) and z.sum()<=z[i])
    forced={i for a,b,i in broken}
    x=np.array([int(i in forced) for i in range(m)])
    stats.update({family+'_'+k:v for k,v in dict(forced=len(forced),onepairs=len({(a,b) for a,b,i in broken}),
        trip=len(broken),residual=len(fail(c,x)),add=len(add),h2h=len(simple),hflip=len(flips)).items()})
 return stats

def archive(row,R,names):
 if 'before' not in row:return []
 out=[];b=np.array(row['before']);a=np.array(row['after'])
 for i,j in combinations(range(len(a)),2):
    if np.sign(a[i]-a[j])!=np.sign(b[i]-b[j]):
        out.append(dict(tag=row['tag'],a=names[i],b=names[j],original=(b[j]-b[i])/np.prod(R.shape[:2]),clean=(a[j]-a[i])/np.prod(R.shape[:2])))
 return out

if __name__=='__main__':
 more=[];sub=[];flips=[];sens=[];trim=[];ex=[]
 for tag,R,names,cols,ds,meta in chain(wei(),external()):
    n,g,m=R.shape
    more.append(dict(tag=tag,**summarize(R,names)))
    if ds is None:continue
    flips.extend(archive(meta,R,names))
    if tag.startswith("cellular"):
        keep=[i for i,z in enumerate(names) if z not in ('baseReg','baseMLP')]
        X=R[:,:,keep];C=matrix(X)
        for family in ('uniform','simplex','near'):
            c=cert(C,n,family);opt=optimize(c,masks(len(keep)))[0]
            trim.append(dict(tag=tag,family=family,m=len(keep),at_risk=len(fail(c,np.zeros(len(keep),int))),pairs=len(c['pairs']),opt=opt.sum()))
    for label in sorted(set(ds)):
        A=R[ds==label]
        C=matrix(A)
        for family in ('uniform','simplex','near'):
            c=cert(C,len(A),family);opt=optimize(c,masks(m))[0]
            sub.append(dict(tag=tag,dataset=label,n=len(A),family=family,m=m,at_risk=len(fail(c,np.zeros(m,int))),pairs=len(c['pairs']),opt=opt.sum()))
    # uniform metric descriptive stress test. For each strictly ordered pair, count ties separately.
    C=matrix(R).sum(0)
    S=C.sum(1)
    for i,j in permutations(range(m),2):
        if S[i]>=S[j]:continue
        D=C[j]-C[i]
        margin=D.sum()/(g*n)
        other=np.delete(D,[i,j])
        after=D.sum()-other
        if (after<0).any():
            k=np.argmax(np.where(np.isin(np.arange(m),[i,j]),-1e15,D))
            ex.append(dict(tag=tag,a=names[i],b=names[j],drop=names[k],before=margin,after=after.min()/(g*n),rankA=int((S<S[i]).sum()+1),rankB=int((S<S[j]).sum()+1)))
        sens.append(dict(tag=tag,margin=margin,m=m,one=(after<=0).sum(),strict=(after<0).sum(),rank=int((S<S[i]).sum()+1)))
    print(tag,flush=True)
 for k,d in [('more',more),('slices',sub),('cpa',flips),('trim',trim),('uniform',sens),('examples',ex)]:
    pd.DataFrame(d).to_csv('results/'+k+'.csv',index=False)
