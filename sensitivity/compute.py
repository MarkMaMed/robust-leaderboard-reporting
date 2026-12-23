"""Follow-up on primary free-cut coverage, one optional exit."""
import sys,json,csv,gzip
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations,permutations,product
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from readers import readers as r
from live.verify import IntegerProof
from reader_coverage.solve import optimize,minimal_masks,write_rows
B,I,O=r.B,r.I,r.O
def solve_graph(q,edges,masks,equal):
    select=r.maxset(q,edges)
    proof=IntegerProof(q,edges)
    n=len(select)
    proof.rule_out([(proof.universe,n+1)])
    out={'length':n}
    docs=[select]
    for target in (None,n):
        selected,t=optimize(q,edges,masks,equal if target is None else np.ones(q,dtype=bool),target)
        assert not any(a in selected and b in selected for a,b in edges)
        assert target==None or len(selected)==n
        mask=sum(1<<i for i in selected)
        assert t==min((mask&x).bit_count() for x in masks)
        proof.rule_out(([(proof.universe,n)] if target else [])+[(m,t+1) for m in masks])
        out['coverage' if target is None else 'longest']=t
        docs.append(selected)
    proof.partition.cache_clear()
    return out,docs

def one(tag):
    doc=r.load_gzip(B/'entrant_margin/results'/f'{tag}.json.gz')
    for u,v,level,*_ in doc['witnesses']['integer']:
        if type(level) is not int or not 0<=level<6:
            raise ValueError('Threshold index outside six weak levels')
        if type(u) is not int or type(v) is not int or not 0<=u<v<len(doc['pairs']):
            raise ValueError('Invalid vertex pair')
    family,top=tag.rsplit('_',1)
    raw=np.concatenate(list(r.archived_ranks(I/f'{family}_performance_top{top}.csv',doc['names'],doc['criteria'],tag.startswith('genetic')).values()))
    C=r.matrix(raw)
    n,g,m=raw.shape
    out=[];caps={};cert={}
    for ix in range(7):
        strict=int(ix==6)
        if not strict:
            layer=doc['layers'][ix]
            margin=F(layer['margin'])
            ids=layer['eligible']
            loc={val:k for k,val in enumerate(ids)}
            pairs=[doc['pairs'][i] for i in ids]
            common={(loc[i],loc[j]) for i,j,t,*_ in doc['witnesses']['integer'] if t>=ix}
            assert len(common)==layer['integer']['edges']
        else:
            data=r.load_gzip(B/'entrant_strict/results'/f'{tag}.simplex.json.gz')
            margin=F(1,4)
            pairs=data['pairs']
            common={tuple(z[:2]) for z in data['results']['both']['witnesses']}
        a,b=np.array(pairs).T
        ch=(C[:,b,:]-C[:,a,:]).transpose(1,2,0)
        old=ch.sum(axis=1)
        slack=margin.denominator*old-margin.numerator*n
        assert (slack.max(axis=1)>=0).all()
        corners=[r.corners(v,np.eye(g,dtype=int).tolist()) for v in slack.tolist()]
        eq=slack.sum(axis=1)>=0
        adv=C[:,a,b].T
        E={};masks=[];stats=Counter()
        for d in range(-1,m):
            low=old-adv-(ch[:,d,:] if d>=0 else 0)
            risky=np.flatnonzero(eq&(a!=d)&(b!=d)&(low.sum(axis=1)<=-strict))
            present=sum(1<<int(i) for i in np.flatnonzero(eq&(a!=d)&(b!=d)))
            masks.extend([present^(1<<int(i)) for i in risky] or [present])
            choices={}
            for i,x in enumerate(low.tolist()):
                if d in pairs[i]:continue
                active=[(w,-r.dot(w,x)-strict) for w in corners[i] if r.dot(w,x)<=-strict]
                if active:choices[i]=active
            for i,j in combinations(choices,2):
                if (i,j) in E:continue
                key=tuple(pairs[i]+pairs[j])
                if key not in caps:caps[key]=r.capacity(raw,pairs[i],pairs[j])
                c=caps[key]
                for (u,L),(v,T) in product(choices[i],choices[j]):
                    k=r.pack(u,v,c,L,r.dot(c,v)-T,stats)
                    if k is None:continue
                    assert r.dot(slack[i].tolist(),u)>=0 and r.dot(slack[j].tolist(),v)>=0
                    assert r.dot(low[i].tolist(),u)+r.dot(k,u)<=-strict
                    assert r.dot(low[j].tolist(),v)+r.dot(c,v)-r.dot(k,v)<=-strict
                    E[i,j]=[d,u,v,k]
                    break
        assert common<=E.keys()
        if ix==2:
            control=r.load_gzip(B/'reader_coverage/reader-graphs'/f'{tag}.simplex.both.json.gz')
            assert pairs==control['pairs'] and E.keys()=={tuple(x[:2]) for x in control['union']}
        row=dict(view=tag,margin=str(margin),strict=strict,eligible=len(pairs),equal=int(eq.sum()))
        solution={'pairs':pairs,'across':[[*e,*x] for e,x in sorted(E.items())]}
        for col,edges in [('per',common),('union',set(E))]:
            values,chosen=solve_graph(len(pairs),edges,minimal_masks(masks),eq)
            solution[col+'_lists']=chosen
            row[col+'_edges']=len(edges)
            row.update({col+'_'+k:v for k,v in values.items()})
        cert[ix]=solution
        out.append(row)
    with gzip.open(O/f'{tag}.json.gz','wt') as f:json.dump(cert,f,separators=(',',':'))
    print(tag,flush=True)
    return out
if __name__=='__main__':
    if not __debug__:raise RuntimeError()
    with ProcessPoolExecutor(r.cfg.workers) as pool:
        groups=list(pool.map(one,r.VIEWS))
    write_rows(O/'views.csv',[row for block in groups for row in block])
    totals=[]
    for lines in zip(*groups):
        row={k:sum(x[k] for x in lines) for k in lines[0] if k not in ('view','margin','strict')}
        totals.append(dict(margin=lines[0]['margin'],strict=lines[0]['strict'],**row))
    write_rows(O/'totals.csv',totals)

