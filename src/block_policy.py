"""Block-specific regrets with a common conditional roster, exact enumeration."""
from itertools import product
import pandas as pd, numpy as np, json
from pathlib import Path
from core import masks
from collections import defaultdict

groups=defaultdict(list)
for e in json.load(open("results/block_events.json")):
    view,block=e['tag'].rsplit('_',1)
    groups[view,e['space'],int(block)].append(e)

out=[]
cross=pd.read_csv("results/block.csv")
for view,space in sorted(set(k[:2] for k in groups)):
    names=json.load(open('results/'+view+'.json'))['names']
    m=len(names);assert m==14
    ix=np.flatnonzero(masks(m).sum(1)==m//2)
    costs=[]
    for b in (1,2,3):
        events=groups[view,space,b]
        D=[sum(1<<names.index(p) for p in e['drop'].split('|')) for e in events]
        assert len(set(D))==len(D)==m*(m+1)//2
        vals=np.array([e['joint'] for e in events])
        costs.append((((ix[:,None]&D)==0)*vals).max(axis=1))
    costs=np.array(costs)
    oracle=costs.min(1)
    excess=costs-oracle[:,None]
    def pick(rows):
        r=excess[rows]
        return np.lexsort((ix,r.sum(0),r.max(0)))[0]
    common=pick([0,1,2])
    assert excess[:,common].max()==excess.max(0).min()
    targets=[pick([i for i in range(3) if i!=b]) for b in range(3)]
    transfer=[costs[b,p] for b,p in enumerate(targets)]
    checks=cross[(cross.tag==view)&(cross.space==space)]
    assert len(checks)==6
    for row in checks.itertuples():
        assert ix[pick([row.train-1])]==row.mask and costs[row.test-1,pick([row.train-1])]==row.test_transfer
    out.append(dict(tag=view,space=space,oracle=sum(oracle),max_regret=excess[:,common].max(),
        common_mask=ix[common],common_value=costs[:,common].sum(),transfer2=sum(transfer),transfer1_twice=checks.test_transfer.sum(),
        held_out_masks='|'.join(str(ix[t]) for t in targets),held_out_J='|'.join(map(str,transfer))))
df=pd.DataFrame(out)
df.to_csv("results/block_policy.csv",index=False)
print(df.to_string(index=False));print(df.groupby('space').sum(numeric_only=True))
