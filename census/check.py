"""Cross-check coverage, aggregate counts and the overlapping diagnostic."""
import argparse,gzip,json,csv
from collections import Counter,defaultdict
from pathlib import Path
D=Path(__file__).resolve().parent
def load(p):
    with (p/'views.csv').open(newline='') as f:return list(csv.DictReader(f))
def indices(path):
    with gzip.open(path/'indices.json.gz','rt') as f:return json.load(f)
def verify(path):
    rows=load(path)
    first={}
    data=indices(path)
    assert len(rows)==len(data)==2*8670
    assert len({(r['tag'],r['dataset'],r['operation'],r['space']) for r in rows})==len(rows)
    groups=defaultdict(Counter)
    for r,(a,b) in zip(rows,data,strict=True):
        idx=r['tag'],r['dataset'],r['space']
        first.setdefault(idx,r)
        n=int(r['eligible'])
        assert len(set(a))==len(a)==int(r['integral_list'])==int(r['integral_upper'])
        assert len(set(b))==len(b)==int(r['fractional_list'])==int(r['fractional_upper'])
        assert all(0<=i<n for i in a+b) and len(a)>=len(b)
        assert n*(n-1)//2==int(r['selected_pair_tests'])
        assert 0<=int(r['fractional_only_edges'])==int(r['fractional_edges'])-int(r['integral_edges'])
        for t in ('all',r['tag']):
            u=groups[t,r['space']]
            u.update({k:int(v) for k,v in r.items() if k not in ('space','tag','criteria','dataset','operation','incumbents','incomplete_cases')})
            u['cases']+=1;u['extra']+=int(r['fractional_only_edges'])>0;u['shorter']+=len(a)>len(b)
    assert len(first)==164 and len(groups)==26
    for r in load(D.parent/'slices'):
        r['selected_pair_tests']=r.pop('eligible_pairs')
        assert r==first[r['tag'],r['dataset'],r['space']]
    with (path/'totals.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            key=(r.pop('tag'),r.pop('space'))
            got=groups.pop(key)
            for k,v in r.items():assert int(v)==got[k],(key,k,v,got[k])
        assert not groups
    assert rows==load(D) and data==indices(D)
    print('All 17,340 rows, 34,680 lists, 26 summary rows and 164 sample rows match.')
if __name__=='__main__':
    if not __debug__:raise SystemExit("Assertions required")
    ap=argparse.ArgumentParser()
    ap.add_argument('--replay',type=Path,default=D)
    verify(ap.parse_args().replay)
