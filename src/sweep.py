"""Weight-radius sensitivity, directions, matched and normalized margins, example release."""
import pandas as pd,numpy as np,json
from fractions import Fraction
import core
from selective import losses
def run(tag):
 d=json.load(open('results/'+tag+'.json'));names=d['names']
 C=np.load('results/'+tag+'.npz')['C'];n=d['summary']['n'];m=len(names)
 zero=np.zeros(m,int);B=core.masks(m);S=B.sum(1)
 o=[]
 for rho in [0,1,5,10,25,50,75,100]:
    c=core.cert(C,n,Fraction(rho,100))
    lost=core.fail(c,zero)
    bi={x for x in c['pairs'] if x[::-1] in c['pairs']}
    o.append(dict(tag=tag,rho=rho,N=len(c['pairs']),u=len(c['pairs'])-len(bi),b=len(bi),f=len(lost),uf=len(lost-bi),bf=len(lost&bi),
            opt=core.optimize(c,B)[0].sum()))
 for r in [Fraction(1,50),Fraction(1,20),Fraction(1,10)]:
    c=core.cert(C,n,tau=r*(m-1))
    o.append(dict(tag=tag,rho=-int(100*r),N=len(c['pairs']),f=len(core.fail(c,zero)),opt=core.optimize(c,B)[0].sum()))
 c=core.cert(C,n)
 ix=np.flatnonzero(S==m//2);X=B[ix]
 h=ix[losses(c,X).argmin()]
 keep=B[h]
 lost=core.fail(c,keep)
 ex=dict(names=names,metrics=d['criteria'],chosen=[names[i] for i in np.flatnonzero(keep)],claims=[])
 for a,b in c['pairs']:
    D=C[:,b]-C[:,a]
    rec=[]
    for w in core.vertices(D,n,'simplex',Fraction(1,4)):
        z=w@D
        survive=[j for j in range(m) if j in [a,b] or keep[j] or z[j]<0]
        rec.append((Fraction(int(z[survive].sum()),n*int(w.sum())),w.tolist(),[names[j] for j in survive]))
    p,w,roster=min(rec)
    assert (p<=0)==((a,b) in lost)
    ex['claims'].append(dict(a=names[a],b=names[b],lead_sums=D.sum(1).tolist(),cases=n,certified=bool(p>0),
       min_after=str(p),min_weights=w,min_roster=roster))
 open('results/policy_'+tag+'.json','w').write(json.dumps(ex,indent=1))
 return o
if __name__=='__main__':
 out=[]
 for t in pd.read_csv('results/audit.csv').tag:out+=run(t)
 df=pd.DataFrame(out);df.to_csv('results/sweep.csv',index=False)
 print(df[~df.tag.str.startswith('ae_')].groupby('rho').sum(numeric_only=True))
