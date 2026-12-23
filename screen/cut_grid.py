"""Compare ordinal cuts using the released numerical values on either grid."""
from fractions import Fraction
from frozen_inputs import final_rows,load_boundary,visible_positions
from proxy import table
rows=final_rows()
idx=visible_positions(rows)
sign=(-1,-1,1)
def orient(x):return [Fraction(x[k])*s for k,s in zip(('DES','PDS','MAE'),sign)]
old=[orient(rows[i-1]) for i in idx]
new=table('zero')[:,:3]
def cut(v,grid):
 return tuple((sum(row[j]<a for row in grid),sum(row[j]==a for row in grid)) for j,a in enumerate(v))
missing=[orient(x) for x in rows if x['shown']=='0']
delta=[(cut(v,old),cut(v,new)) for v in missing]
print('changes, per column:',*[sum(x[j]!=y[j] for x,y in delta) for j in range(3)])
print('max absolute cut shift:',max(abs(a[0]-b[0]) for x,y in delta for a,b in zip(x,y)))
print('distinct complete cuts:',sum(x!=y for x,y in delta))
from pathlib import Path
from argparse import ArgumentParser
import verify_proxy as vp
import proxy
from frozen_inputs import FINAL,GENERALIST
from itertools import combinations
import json
def run(out,generate):
 assert [sum(x[j]!=y[j] for x,y in delta) for j in range(3)]==[0,1,0]
 meta=load_boundary()
 z=[Fraction(a)*b for a,b in zip(meta['boundary_scores'],sign)]
 assert cut(z,old)==cut(z,new)==((24,0),(17,0),(2,0))
 assert all((old[i][j]<old[k][j])==(new[i][j]<new[k][j]) and
            old[i][j]!=old[k][j] and new[i][j]!=new[k][j]
            for i,k in combinations(range(25),2) for j in range(3))
 hidden,boundary=vp.proxy_input(FINAL,meta)
 def final_visible(mode):
  p=table(mode)
  p[:,:3]=old
  return p
 def dataset(mode):
  board=vp.parse_board(GENERALIST,mode)
  return tuple(vp.raw_fixed(rows[idx[i]-1][k] for k in vp.METRICS[:3])+tuple(x[3:]) for i,x in enumerate(board))
 proxy.table=final_visible
 out.mkdir(exist_ok=True,parents=True)
 for mode in ('zero','last'):
  if generate:proxy.calculate(mode,meta,out)
  def events(p):
   return {tuple(row[:5]) for row in json.loads((p/(mode+'_proxy.json')).read_text())['events']}
  x,y=events(Path(__file__).resolve().parent),events(out)
  print(mode,'lost',len(x-y),'gained',len(y-x),'total',len(y))
  assert x==y, (mode,len(x-y),len(y-x))
  vp.verify_proxy(mode,out,GENERALIST,meta,hidden,boundary,alternate=dataset(mode))
if __name__=='__main__':
 if not __debug__: raise ValueError('Enable assertions')
 parser=ArgumentParser()
 parser.add_argument('--generate',action='store_true')
 parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'ordinal')
 args=parser.parse_args()
 run(args.out,args.generate)

