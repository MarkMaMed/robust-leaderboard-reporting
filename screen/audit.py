"""Ordinal screening audit on a pinned public Generalist and Final leaderboard.
No new scores inferred. All counts are conditional existence results."""
import argparse,csv,io,json
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from frozen_inputs import GENERALIST, extract, load_boundary, pinned_text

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

def complete(p,step,fix=None):
 r=ranks(p)
 Q=[];M=[];slots=[]
 for j in range(7):
  t=sorted(set(p[:,j]))
  for pos in range(len(t)+1):
   Q.append(p[:,j]>=t[pos] if pos<len(t) else np.zeros(25))
   M.append([i==j for i in range(7)])
   slots.append((j,pos))
 Q=np.array(Q,dtype=int).T
 M=np.array(M,dtype=int).T
 a=np.vstack([M,np.diff(Q,axis=0)])
 b=np.r_[np.full(7,25),step-np.diff(r.sum(axis=1))]
 ub=b.copy()
 if fix is not None:
  ub[7:][~fix]=400
 res=milp(Q.sum(axis=0),integrality=1,bounds=Bounds(0,25),constraints=LinearConstraint(a,b,ub))
 if res.x is None:return
 count=np.rint(res.x).astype(int)
 assert np.all(a@count>=b) and np.all(a@count<=ub)
 out=np.zeros((50,7),int)
 for j in range(7):
  t=sorted(set(p[:,j]))
  rank=0;free=[]
  for pos in range(len(t)+1):
   for k in range(count[slots.index((j,pos))]):
    rank+=1;free.append(rank)
   if pos<len(t):
    ids=np.flatnonzero(p[:,j]==t[pos])
    out[ids,j]=rank+1;rank+=len(ids)
  out[25+np.argsort(-out[25:].sum(axis=1),kind="stable"),j]=free
 assert np.array_equal(out,ranks(out))
 if out[25:].sum(axis=1).min()<=out[24].sum():return
 return out

def extrema(p,a,b,c,d):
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
  new={}
  for (i,l),cuts in S.items():
   for (x,y),t in points.items():new[i+x,l+y]=cuts+[t]
  S={k:m for k,m in new.items() if not any(x>=k[0] and y>=k[1] and (x,y)!=k for x,y in new)}
 return S
def study(mode,out):
 p=table(mode);pairs=list(combinations(range(25),2))
 Q=(p[None,:,:]<p[:,None,:]).sum(axis=2)
 def gain(a,b,e):return int(Q[b,e]-Q[a,e])
 def needed(a,b,e):return int(2+b-a-gain(a,b,e))
 def fits(a,b,e):return e not in (a,b) and needed(a,b,e)<=Q[a,b]
 cache={};certs=[];masks=[];rows=[];all_pairs=set()
 for e in range(25):
  cand=[t for t in pairs if fits(*t,e)]
  old=[t for t in cand if needed(*t,e)<=0]
  yes=[];sep=[]
  for (a,b),(c,d) in combinations(cand,2):
   key=(a,b,c,d)
   if key not in cache:cache[key]=extrema(p,*key)
   lx,ly=needed(a,b,e),needed(c,d,e)
   sep.append(key)
   ok=next((cuts for (x,y),cuts in cache[key].items() if x>=lx and y>=ly),None)
   if ok is None:continue
   yes.append([*key,ok])
   all_pairs.add(key)
  rows.append(dict(entrant=e,erase_only=len(old),potential=len(cand),separate=len(sep),common=len(yes),witnesses=yes))
 # The endpoint-order bound uses no hidden values. Certify tightness by a
 # finite library of full 50-row worlds attaining minimum required spacings.
 masks_wanted={tuple(sorted(set(range(a,b))|set(range(c,d)))) for a,b,c,d in all_pairs}
 for e in range(25):
  for a,b in pairs:
   if fits(a,b,e):masks_wanted.add(tuple(range(a,b)))
 unresolved=[]
 for want in sorted(masks_wanted,key=lambda z:(-len(z),z)):
  if any(all(mask[k] for k in want) for mask in masks):continue
  fix=np.isin(np.arange(24),want)
  x=complete(p,1,fix)
  if x is None:unresolved.append(want);continue
  masks.append(np.diff(x[:25].sum(1))==1)
  certs.append(x.tolist())
 unresolved=[w for w in unresolved if not any(all(m[k] for k in w) for m in masks)]
 print('unresolved',mode,len(unresolved),unresolved[:8],'certified by',len(certs),'worlds',flush=True)
 if unresolved:
  raise RuntimeError(f'{mode}: {len(unresolved)} unresolved rank-spacing certificates')
 stats={k:sum(row[k] for row in rows) for k in ['erase_only','potential','separate','common']}
 stats['active_rosters']=sum(bool(row['common']) for row in rows)
 stats['max_common']=max(row['common'] for row in rows)
 print(mode,stats,len(all_pairs),flush=True)
 report=dict(mode=mode,summary=stats,worlds=certs,unresolved=unresolved,rosters=rows)
 (out/(mode+'.json')).write_text(json.dumps(report,separators=(',',':'))+'\n')
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--source',type=Path)
 parser.add_argument('--output',type=Path,required=True)
 opts=parser.parse_args();opts.output.mkdir(parents=True,exist_ok=True)
 board=extract(opts.source) if opts.source else load_boundary()
 (opts.output/'boundary.json').write_text(json.dumps(board,indent=2)+'\n')
 for mode in ('zero','last'):study(mode,opts.output)
