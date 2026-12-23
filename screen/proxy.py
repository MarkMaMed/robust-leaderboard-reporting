"""Ordinal screening audit on a pinned public Generalist and Final leaderboard.
No new scores inferred. All counts are conditional existence results."""
import argparse,csv,io,json
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from frozen_inputs import GENERALIST, extract, load_boundary, pinned_text
from frozen_inputs import final_rows

def ranks(x):
 return 1+(x[:,None,:]>x[None,:,:]).sum(axis=1)
def table(mode):
 lines=list(csv.reader(io.StringIO(pinned_text(GENERALIST), newline='')))[1:]
 assert [int(r[1]) for r in lines]==list(range(1,26))
 # The three Final proxy metrics must be observed for every displayed team.
 if not all(all(row[2:5]) for row in lines):
  raise ValueError("Final proxy columns must be complete among displayed entries")
 return oriented([row[2:] for row in lines],mode)
def oriented(rows,mode):
 if mode not in ('zero','last') or not rows or any(len(r)!=7 for r in rows):
  raise ValueError("Expected seven metrics and a named missing-value convention")
 columns=[]
 for col,sign in zip(zip(*rows),(-1,-1,1,-1,-1,-1,-1)):
  # Small values win after orientation. A missing score in last mode
  # trails all *visible* levels, irrespective of the metric's polarity.
  levels=[sign*Fraction(t) for t in col if t]
  fill=Fraction(0) if mode=='zero' else max(levels,default=Fraction(0))+1
  columns.append([sign*Fraction(t) if t else fill for t in col])
 return np.array(columns,dtype=object).T

def prefix(p):
 t=final_rows()
 hidden=[[Fraction(x[k]) for k in ('DES','PDS','MAE')] for x in t if x['shown']=='0']
 assert len(hidden)==25
 return ranks(np.vstack((p[:,:3],np.array(hidden)*[-1,-1,1])))
def extrema(p,a,b,c,d,known):
 # x,y ordered post winners over their challengers. The boundary additions
 # harm the two leads by signed decreases 1{row beats a} - 1{row beats b}.
 S={(0,0):[]}
 for j,col in enumerate(p.T):
  u,v,w,z=col[[a,b,c,d]]
  points={}
  for k,t in enumerate(sorted(set(col))):
   pts=(int(t<=u)-int(t<=v),int(t<=w)-int(t<=z))
   points[pts]=k
  points[(0,0)]=len(set(col))
  if j<3:
   x=known[j]
   points={(int(x<u)-int(x<v),int(x<w)-int(x<z)):sum(y<=x for y in set(col))}
  new={}
  for (i,l),cuts in S.items():
   for (x,y),t in points.items():new[i+x,l+y]=cuts+[t]
  S={k:m for k,m in new.items() if not any(x>=k[0] and y>=k[1] and (x,y)!=k for x,y in new)}
 return S
def calculate(mode,boundary,out):
 p=table(mode);pairs=list(combinations(range(25),2))
 Q=(p[None,:,:]<p[:,None,:]).sum(axis=2)
 known=np.array(list(map(Fraction,boundary['boundary_scores'])))*[-1,-1,1]
 fixed=(p[:,:3]>known).sum(axis=1)
 def gain(a,b,e):return int(Q[b,e]-Q[a,e])
 def needed(a,b,e):return int(2+b-a-gain(a,b,e))
 def fits(a,b,e):return e not in (a,b) and needed(a,b,e)<=int(fixed[a]-fixed[b]+(p[a,3:]>p[b,3:]).sum())
 from scipy.optimize import linprog
 z=prefix(p);r=ranks(p);r[:,:3]=z[:25]
 U=[];M=[];slots=[]
 for j in range(3,7):
  t=sorted(set(p[:,j]))
  for pos in range(len(t)+1):
   U.append(p[:,j]>=t[pos] if pos<len(t) else np.zeros(25))
   M.append([i==j for i in range(3,7)])
   slots.append((j,pos))
 U=np.array(U,dtype=np.int64).T
 M=np.array(M,dtype=np.int64).T
 worlds=[];sums=[];rejected={};unresolved=set()
 def decide(a,b,c,d,lx,ly):
  k=(a,b,c,d,lx,ly)
  for i,S in enumerate(sums):
   if S[b]-S[a]<=lx and S[d]-S[c]<=ly:return i
  if k in rejected:return -1
  T=np.vstack([np.diff(np.eye(25,dtype=np.int64),axis=0),np.eye(25,dtype=np.int64)[[a,c]]-np.eye(25,dtype=np.int64)[[b,d]]])
  A=T@U;B=T@r.sum(axis=1)+np.r_[np.full(24,-1),lx,ly]
  res=linprog(np.r_[B,np.full(4,25)],A_ub=np.c_[A.T,-M.T],b_ub=np.zeros(len(slots)),A_eq=[np.r_[np.ones(26),np.zeros(4)]],b_eq=[1],bounds=[(0,None)]*26+[(None,None)]*4,method="highs")
  if res.success and res.fun<-1e-7:
   for scale in (10**4,10**8):
    y=np.rint(res.x[:26]*scale).astype(np.int64)
    if min(y)>=0 and y@B+25*sum(max((y@A)[m>0]) for m in M)<0:
     rejected[k]=y.tolist();return -1
  res=milp(U.sum(axis=0),integrality=1,bounds=Bounds(0,25),constraints=[LinearConstraint(A,-B,np.inf),LinearConstraint(M,25,25)])
  if res.x is None:unresolved.add(k);return -2
  count=np.rint(res.x).astype(np.int64)
  assert np.all(A@count+B>=0) and np.all(M@count==25)
  v=np.zeros((50,7),int);v[:,:3]=z
  for j in range(3,7):
   t=sorted(set(p[:,j]))
   rank=0;free=[]
   for pos in range(len(t)+1):
    for _ in range(count[slots.index((j,pos))]):
     rank+=1;free.append(rank)
    if pos<len(t):
     ids=np.flatnonzero(p[:,j]==t[pos])
     v[ids,j]=rank+1;rank+=len(ids)
   v[25+np.argsort(-v[25:].sum(axis=1),kind="stable"),j]=free
  assert np.array_equal(v,ranks(v))
  S=v.sum(axis=1)
  assert S[b]-S[a]<=lx and S[d]-S[c]<=ly and np.all(np.diff(S[:25])>0)
  if min(S[25:])<=S[24]:unresolved.add(k);return -2
  worlds.append(v.tolist());sums.append(S)
  return len(worlds)-1
 cache={};events=[];stats=[]
 for e in range(25):
  cand=[t for t in pairs if fits(*t,e)]
  tot=0
  for (a,b),(c,d) in combinations(cand,2):
   key=(a,b,c,d)
   if key not in cache:cache[key]=extrema(p,*key,known)
   for (x,y),cuts in cache[key].items():
    lx=x+gain(a,b,e)-2;ly=y+gain(c,d,e)-2
    if lx<b-a or ly<d-c:continue
    i=decide(a,b,c,d,lx,ly)
    if i>=0:
     events.append([e,*key,cuts,i]);tot+=1;break
  stats.append(tot)
 print(mode,sum(stats),stats,len(worlds),len(rejected),len(unresolved),flush=True)
 if unresolved:
  raise RuntimeError(f'{mode}: {len(unresolved)} unresolved proxy certificates')
 (out/(mode+'_proxy.json')).write_text(json.dumps(dict(worlds=worlds,rejected=[[list(k),v] for k,v in rejected.items()],events=events),separators=(',',':'))+'\n')
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--source',type=Path)
 parser.add_argument('--output',type=Path,required=True)
 opts=parser.parse_args();opts.output.mkdir(parents=True,exist_ok=True)
 board=extract(opts.source) if opts.source else load_boundary()
 (opts.output/'boundary.json').write_text(json.dumps(board,indent=2)+'\n')
 for mode in ('zero','last'):calculate(mode,board,opts.output)
