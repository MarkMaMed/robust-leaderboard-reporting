"""Preference changes under a roster-invariant paired win margin."""
from pathlib import Path
import sys,json
from itertools import permutations
from fractions import Fraction
import numpy as np
B=Path.cwd()
sys.path[:0]=[str(B),str(B/'blocks'),str(B/'reader_coverage')]
from menus.independent import raw_counts
import run as blocks

def analyze(tag,inputs):
    arch=json.loads((B/'results'/f'{tag}.json').read_text())
    file=tag.rsplit('_',1)
    name=f'{file[0]}_performance_top{file[1]}.csv'
    n=arch['summary']['n']
    sources=json.loads((B/'reader_coverage/sources.json').read_text())
    C=raw_counts(inputs/name,sources['inputs/'+name]['sha256'],arch['names'],
                 arch['criteria'],n,{'CPA'} if tag.startswith('genetic') else set()).sum(axis=0)
    assert np.array_equal(C,np.load(B/'results'/(tag+'.npz'))['C'])
    R=C.sum(axis=2)
    g,m=R.shape
    out=[0]*7
    for a,b in permutations(range(m),2):
        q=(4*(R[:,b]-R[:,a])-n).tolist()
        w=(C[:,b,a]-C[:,a,b]).tolist()
        if sum(q)>=0:
            out[0]+=1
            out[1]+=int(sum(w)<0)
            out[2]+=int(sum(w)==0)
        if max(q)<0:continue
        out[3]+=1
        # Both quantities affine. The minimum is attained on a simplex axis
        # or on its edge where the old lead reaches a quarter rank.
        values=[Fraction(v) for u,v in zip(q,w) if u>=0]
        values.extend(Fraction(q[i]*w[j]-q[j]*w[i],q[i]-q[j])
                      for i,j in permutations(range(g),2) if q[i]>0>q[j])
        out[4]+=int(min(values)<0)
        out[5]+=int(min(values)==0)
        out[6]+=int(max(values)<=0)
    return out

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    print('view,equal_eligible,equal_opposite,equal_tie,eligible,sometimes_opposite,worst_tie,never_positive')
    rows=[]
    for tag in blocks.VIEWS:
        data=analyze(tag,Path(sys.argv[1]))
        rows.append(data)
        print(tag,*data,sep=',')
    print('total',*map(sum,zip(*rows)),sep=',')
