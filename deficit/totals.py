"""Reconcile the fixed-template length results, sensitivity controls and manuscript."""
import argparse,csv,json
from pathlib import Path
if not __debug__:raise RuntimeError("Enable assertions")
p=argparse.ArgumentParser()
p.add_argument('--verified',type=Path,required=True)
args=p.parse_args()
def read(f):
    with Path(f).open(newline='') as source:return list(csv.DictReader(source))
def by(f,field='denominator'):
    rows=read(f)
    return {(row['view'],int(row[field])):row for row in rows if row['view']!='total'}
fixed=by('deficit/fixed/fixed_audit.csv','den')
per=by(args.verified)
across=by('deficit/fixed/verified.csv')
assert len(per)==24 and fixed.keys()==across.keys()==per.keys()
for k,r in per.items():
    assert int(r['length'])==int(fixed[k]['one_per'])
    assert int(across[k]['length'])==int(across[k]['upper'])==int(fixed[k]['three_across_lower'])
    assert int(across[k]['initial_upper'])==int(fixed[k]['three_across_upper'])
for d,expected in [(1,(520,508,6,1,-4)),(20,(568,544,7,2,8))]:
    rows=[(i,int(per[i,j]['length']),int(across[i,j]['length'])) for i,j in per if j==d]
    got=(sum(x for _,x,y in rows),sum(y for _,x,y in rows),sum(x>y for _,x,y in rows),
         sum(x==y for _,x,y in rows),sum(x-y for i,x,y in rows if not i.startswith('cellular_iid')))
    print(d,got)
    assert got==expected
assert sum(len(json.loads(path.read_text())['selected']) for path in Path('deficit/per/results').glob('*.json'))==381
assert read('deficit/extended.csv')[-1]['k3_upper']=='368'
