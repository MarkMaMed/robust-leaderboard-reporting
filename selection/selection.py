"""Count lexicographic optima with a one-loss secondary objective.
Use the unmodified graphs generated from the anonymous package.
"""
import json, csv, sys
from pathlib import Path
from fractions import Fraction
from argparse import ArgumentParser
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np

def lex_value(n,E,q,bad):
    # Encode (length, qualification count) lexicographically.
    M=n+1
    a=[0]*n
    for i,j in E:
        a[i]|=1<<j
        a[j]|=1<<i
    @lru_cache(maxsize=500000)
    def best(G):
        if G==0:return 0,1
        C=Q=G&-G
        while Q:
            v=Q&-Q; Q^=v
            U=(a[v.bit_length()-1]&G)&~C
            C|=U;Q|=U
        if C!=G:
            i,b=best(C);j,c=best(G^C)
            return i+j,b*c
        H=G
        degree=n+1
        while H:
            v=H&-H;H^=v
            near=G&a[v.bit_length()-1]
            if near.bit_count()<degree:
                degree=near.bit_count();K=near|v
        val=cnt=0
        while K:
            v=K&-K;K^=v;G^=v
            i=v.bit_length()-1
            x,b=best(G&~a[i]);x+=M+int(q[i])
            if x>val:val=x;cnt=b
            elif x==val:cnt+=b
        return val,cnt
    G=(1<<n)-1
    raw,c=best(G)
    disabled,b=best(G & ~sum(1<<int(i) for i in np.flatnonzero(bad)))
    best.cache_clear()
    # If a maximizer without a penalty exists, only unpenalized optima work.
    # If the gap is one, both families are optimal and they are disjoint.
    if raw==disabled:val,count=raw,b
    else:val,count=raw-1,c+(b if disabled==raw-1 else 0)
    return (*divmod(val,M),count)

def task(args):
    bundle,graphs,inputs,tag=args
    sys.path.insert(0,str(bundle/'blocks'))
    import run as blocks
    meta=json.loads((bundle/'results'/(tag+'.json')).read_text())
    family,top=tag.rsplit('_',1)
    raw=blocks.archived_ranks(inputs/f'{family}_performance_top{top}.csv',meta['names'],meta['criteria'],tag.startswith('genetic'))
    for_hold=[]
    for h,model in enumerate(meta['names']):
        reduced={k:np.delete(r,h,axis=-1) for k,r in raw.items()}
        names=meta['names'][:h]+meta['names'][h+1:]
        C=sum((r[...,None]>r[:,:,None,:]).sum(axis=0) for r in reduced.values())
        _,P,_,qual,post,ids=blocks.forms(reduced,dict(meta,names=names),C,direct=False)
        q=(qual.sum(axis=-1)>=0)
        n=len(P)
        doc=json.loads((graphs/f'{tag}_{h}.json').read_text())
        for key,z in [('fixed',len(names)),('exception',len(ids))]:
            bad=(post[:z].sum(axis=2)<=0).any(axis=0)&q
            edges=doc[key]['edges']
            i,v,t=lex_value(n,edges,q,bad)
            assert i==len(doc[key]['selected'])
            # Only now use observed conflicts as a diagnostic.
            j,u,g=lex_value(n,edges+doc['actual'],q,bad) if doc['actual'] else (i,v,t)
            assert (j,u)<=(i,v)
            lost=t-(g if (j,u)==(i,v) else 0)
            assert 0<=lost<=t
            for_hold.append(dict(view=tag,entrant=model,policy=key,length=i,coverage=v,optimal=t,exposed=lost,equal_qual=int(sum(q)),susceptible=int(sum(bad))))
    return for_hold

def small_tests():
    # Validate the secondary-objective identity including exact ties and
    # the case where avoiding the penalty shortens the longest list.
    from itertools import product
    n=4
    outcomes=list(combinations(range(n),2))
    for edge_mask in range(1<<len(outcomes)):
        E=[e for i,e in enumerate(outcomes) if edge_mask>>i&1]
        I=[S for S in range(1<<n) if all(not (S>>i&1 and S>>j&1) for i,j in E)]
        for labels in product(range(3),repeat=n):
            q=np.array(labels)>0;bad=np.array(labels)==2
            def value(S):
                ix=[j for j in range(n) if S>>j&1]
                return len(ix),sum(q[ix])-int(any(bad[ix]))
            V=list(map(value,I));T=max(V)
            assert lex_value(n,E,q,bad)==(*T,V.count(T))
    print('4-vertex brute-force checks:',64*81,flush=True)

if __name__=='__main__':
    p=ArgumentParser()
    for k in ('bundle','graphs','inputs','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument("--workers", type=int, default=4)
    cfg=p.parse_args()
    small_tests()
    root=cfg.bundle/'reader_templates'
    base={(r['view'],r['entrant'],r['policy']):r for r in csv.DictReader((root/'frequencies.csv').open())}
    views=list(dict.fromkeys(k[0] for k in base))
    with ProcessPoolExecutor(cfg.workers) as pool:
        rows=sum(pool.map(task,[(cfg.bundle,cfg.graphs,cfg.inputs,t) for t in views]),[])
    assert len(rows)==284
    with cfg.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    risk=lambda r:Fraction(int(r['exposed']),int(r['optimal']))
    for pol in ('fixed','exception'):
        z=[r for r in rows if r['policy']==pol]
        probs=[risk(r) for r in z]
        raw=[base[r['view'],r['entrant'],pol] for r in z]
        for r,b in zip(z,raw):
            assert r['optimal']<=int(b['optimal']) and r['exposed']<=int(b['exposed'])
        print(pol,'length',sum(r['length'] for r in z),'coverage',sum(r['coverage'] for r in z),'some',sum(x>0 for x in probs),'all',sum(x==1 for x in probs),'susceptible rosters',sum(r['susceptible']>0 for r in z),'changed rosters',sum(r['optimal']!=int(b['optimal']) for r,b in zip(z,raw)),'up/down',sum(x>risk(b) for x,b in zip(probs,raw)),sum(x<risk(b) for x,b in zip(probs,raw)),'expected',sum(probs),float(sum(probs)),flush=True)

