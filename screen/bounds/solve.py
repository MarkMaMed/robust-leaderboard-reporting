"""Aggregate screen sensitivity under column-wise score bounds.
Run from the root of the article archive with Python assertions enabled."""
import sys, argparse, json, csv
from fractions import Fraction as F
from collections import defaultdict
from itertools import combinations,product
from pathlib import Path
import numpy as np
from scipy.optimize import linprog,milp,LinearConstraint,Bounds
sys.path.insert(0,str(Path.cwd()/'screen'))
from frozen_inputs import final_rows,load_boundary
from proxy import ranks,table

def options(values,z,radius):
    # Effects on incumbents depend only on how many visible levels tie or beat z.
    # At each cutoff use an attainable value in the closed allowed interval.
    lo,hi=z-radius,z+radius
    sample={lo,hi,z}
    sample.update(v for v in values if lo<=v<=hi)
    result={}
    for x in sorted(sample):
        result[sum(v<=x for v in values)]=x
    return result

def solve(mode,scale,out):
    p=table(mode)
    levels=[sorted(set(col)) for col in p.T]
    board=load_boundary()
    rows=final_rows()
    T=np.asarray([[F(row[k])*s for k,s in zip(('DES','PDS','MAE'),(-1,-1,1))] for row in rows])
    seen=np.array(board['visible_final_positions'])-1
    radius=abs(p[:,:3]-T[seen]).max(axis=0)*scale
    hidden=T[[i for i,t in enumerate(rows) if t['shown']=='0']]
    Z=[F(v)*s for v,s in zip(board['boundary_scores'],(-1,-1,1))]
    zcuts=[sorted(options(levels[j],Z[j],radius[j])) for j in range(3)]
    ranks0=ranks(p)
    levels0=np.stack([np.searchsorted(col,p[:,j]) for j,col in enumerate(levels)],axis=1)
    U=[]; groups=[]; slots=[]; quota=[]
    for j in range(7):
        for i in range(25 if j<3 else 1):
            cuts=options(levels[j],hidden[i,j],radius[j]) if j<3 else dict.fromkeys(range(len(levels[j])+1))
            for k,value in cuts.items():
                U.append(levels0[:,j]>=k)
                groups.append(len(quota))
                slots.append((j,i,k,value))
            quota.append(1 if j<3 else 25)
    U=np.array(U,dtype=np.int64).T
    M=(np.array(groups)[None,:]==np.arange(len(quota))[:,None]).astype(np.int64)
    quota=np.array(quota,dtype=np.int64)
    Q=(p[None,:,:]<p[:,None,:]).sum(axis=2)
    worlds=[]; sums=[]; rejected={}
    def decide(a,b,c,d,lx,ly):
        k=(a,b,c,d,lx,ly)
        for i,S in enumerate(sums):
            if S[b]-S[a]<=lx and S[d]-S[c]<=ly:return i
        if k in rejected:return -1
        e=np.eye(25,dtype=np.int64)
        A0=np.vstack([np.diff(e,axis=0),e[[a,c]]-e[[b,d]]])
        A=A0@U
        B=A0@ranks0.sum(axis=1)+np.r_[np.full(24,-1),lx,ly]
        res=linprog(np.r_[B,quota],A_ub=np.c_[A.T,-M.T],b_ub=np.zeros(len(slots)),A_eq=[np.r_[np.ones(26),np.zeros(len(quota))]],b_eq=[1],bounds=[(0,None)]*26+[(None,None)]*len(quota),method="highs")
        if res.success and res.fun<-1e-7:
            for den in (10**4,10**8):
                y=np.rint(res.x[:26]*den).astype(np.int64)
                dot=y@A
                if min(y)>=0 and int(y@B)+sum(int(q)*int(max(dot[m>0])) for m,q in zip(M,quota))<0:
                    rejected[k]=y.tolist();return -1
        res=milp(U.sum(axis=0),integrality=1,bounds=Bounds(0,25),constraints=[LinearConstraint(A,-B,np.inf),LinearConstraint(M,quota,quota)])
        if res.x is None:raise ValueError(('no bound',mode,scale,k))
        count=np.rint(res.x).astype(np.int64)
        assert np.all(count>=0) and np.all(A@count+B>=0) and np.all(M@count==quota)
        h=hidden.copy()
        freecnt=defaultdict(int)
        for used,(j,i,k,value) in zip(count,slots):
            if not used:continue
            if j<3:h[i,j]=value
            else:freecnt[j,k]+=int(used)
        assert np.all(abs(h-hidden)<=radius)
        v=np.zeros((50,7),int);v[:,:3]=ranks(np.vstack((p[:,:3],h)))
        for j in range(3,7):
            rank=0;free=[]
            for pos in range(len(levels[j])+1):
                for _ in range(freecnt[j,pos]):
                    rank+=1;free.append(rank)
                if pos<len(levels[j]):
                    ids=np.flatnonzero(levels0[:,j]==pos)
                    v[ids,j]=rank+1;rank+=len(ids)
            v[25+np.argsort(-v[25:].sum(axis=1),kind='stable'),j]=free
        assert np.array_equal(v,ranks(v))
        S=v.sum(axis=1)
        assert np.array_equal(S[:25],ranks0.sum(axis=1)+U@count)
        assert S[b]-S[a]<=lx and S[d]-S[c]<=ly and np.all(np.diff(S[:25])>0)
        if min(S[25:])<=S[24]:raise ValueError(('hidden',k))
        worlds.append([v.tolist(),[[str(cell) for cell in row] for row in h]])
        sums.append(S)
        return len(worlds)-1
    def extrema(a,b,c,d):
        S={(0,0):[]}
        for j in range(7):
            def inc(i,k):return int(levels0[i,j]>=k)
            points={(inc(a,k)-inc(b,k),inc(c,k)-inc(d,k)):k for k in
                    (zcuts[j] if j<3 else range(len(levels[j])+1))}
            D={(u+w,v+y):s+[t] for (u,v),s in S.items() for (w,y),t in points.items()}
            S={k:v for k,v in D.items() if not any(i>=k[0] and l>=k[1] and (i,l)!=k for i,l in D)}
        return S
    def gain(a,b,e):return int(Q[b,e]-Q[a,e])
    def fits(a,b,e):
        most=sum(max(int(k<=levels0[a,j])-int(k<=levels0[b,j]) for k in zcuts[j]) for j in range(3))
        most+=int((p[a,3:]>p[b,3:]).sum())
        return e not in (a,b) and 2+b-a-gain(a,b,e)<=most
    pairs=list(combinations(range(25),2))
    cache={};events=[];counts=[];cand=passed=0
    for e in range(25):
        C=[t for t in pairs if fits(*t,e)]
        cand+=len(C)*(len(C)-1)//2
        before=len(events)
        for (a,b),(c,d) in combinations(C,2):
            key=(a,b,c,d);viable=False
            if key not in cache:cache[key]=extrema(*key)
            for (x,y),cuts in cache[key].items():
                lx=x+gain(a,b,e)-2;ly=y+gain(c,d,e)-2
                if lx<b-a or ly<d-c:continue
                viable=True
                i=decide(a,b,c,d,lx,ly)
                if i>=0:
                    events.append([e,*key,cuts,i]);break
            passed+=int(viable)
        counts.append(len(events)-before)
    result=dict(mode=mode,scale=scale,zcuts=zcuts,candidates=cand,screen=passed,counts=counts,worlds=worlds,rejected=[[list(k),v] for k,v in rejected.items()],events=events)
    print(mode,scale,zcuts,cand,passed,len(events),len(worlds),len(rejected),flush=True)
    (out/f'{mode}_{scale}.json').write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--scale',type=int,nargs='+',default=[0,1,2,5,10])
    opts=parser.parse_args()
    opts.output.mkdir(parents=True,exist_ok=True)
    for s in opts.scale:
        assert s>=0
        for m in ('zero','last'):solve(m,s,opts.output)

