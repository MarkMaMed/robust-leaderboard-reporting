"""Force both paths of the certified pair test on bounded fixtures."""
import sys
from collections import defaultdict
from pathlib import Path
from random import Random
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run import generating_simplex,eligible_poly,form,certified,dot
import numpy as np
rng=Random(408)
count=0
positive=0
for g in range(1,7):
    for mode in ['near','simplex']:
        for i in range(50):
            f,h,x,y=[[rng.randrange(-4,5) for _ in range(g)] for j in range(4)]
            poly=generating_simplex(g)
            for j,v in enumerate([f,h]):poly=eligible_poly(poly,form(v,mode),g+j)
            front=[[(j,-j) for j in range(1+rng.randrange(3))] for _ in range(g)]
            d=defaultdict(int)
            a,b=[certified(poly,np.array(x),np.array(y),front,mode,d,[f,h],limit) for limit in (0,256)]
            assert d['fallbacks']>=1 and bool(a)==bool(b)
            for result in (a,b):
                if result:
                    w,p=result
                    assert sum(w)>0 and min(w)>=0 and (mode!='near' or min(w)*4*g>=3*sum(w))
                    assert min(dot(w,f),dot(w,h))>=0
                    assert all(z in v for z,v in zip(p,front))
                    for j,V in enumerate((x,y)):assert dot(w,[v+z[j] for v,z in zip(V,p)])<=0
            count+=1
            positive+=bool(a)
print('Matched forced support tests',count,'feasible',positive)
