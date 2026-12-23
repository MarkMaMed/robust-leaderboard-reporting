"""Run from the artifact root, after compiling as in replay.sh."""
import sys, json, csv, argparse, os
from pathlib import Path
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
import numpy as np

B = Path.cwd()
sys.path[:0] = [str(B), str(B / 'blocks'), str(B / 'reader_coverage')]
import run as blocks
from solve import optimize, reference_masks, write_rows
from reader_templates.correlated import loss_matrix, graph
from live.verify import IntegerProof

def extract(tag, remove):
    meta=json.loads((B/'results'/(tag+'.json')).read_text(encoding='utf-8'))
    stem,top=tag.rsplit('_',1)
    names=meta['names']
    raw=blocks.archived_ranks(I/f'{stem}_performance_top{top}.csv',names,meta['criteria'],tag.startswith('genetic'))
    if remove:
        cols=[i for i,name in enumerate(names) if name not in ('baseReg','baseMLP')]
        assert len(names)-len(cols)==2
        names=[names[i] for i in cols]
        raw={k:v[:,:,cols] for k,v in raw.items()}
    return raw,dict(meta,names=names)

def compute(raw,meta):
    C=sum((r[...,None]>r[:,:,None,:]).sum(axis=0) for r in raw.values())
    n,P,old,q,post,ids=blocks.forms(raw,meta,C,False)
    return C,P,old,q,post,np.array(ids)

def shared(tag,q,profiles,possible):
    if not possible:
        return set()
    # ArithmeticGuard for the compiled stage.
    # Signed 128-bit intermediates include products of two lead evaluations,
    # each on weights formed by intersecting two old qualification planes.
    metrics = q.shape[1]
    q_max = max(1, int(np.abs(q).max()))
    profiles_max = max(1, int(np.abs(profiles).max()))
    if (2 * metrics**2 * q_max**2 * profiles_max)**2 >= 2**125:
        raise ValueError("Continuous graph exceeds signed arithmetic guard")

    path=O/(tag+'.txt')
    data=blocks.invoke(O/'graph',path,q,profiles,sorted(possible))
    blocks.check_witnesses(data,q,profiles)
    return {tuple(w[:2]) for w in data}

def restored(tag,remove,raw,meta,C):
    ranks=C.sum(axis=2)
    rows=[]
    for i,who in enumerate(meta['names']):
        names=meta['names'][:]
        names.pop(i)
        reduced={k:np.delete(v,i,axis=2) for k,v in raw.items()}
        _,P,old,q,_,_=compute(reduced,dict(meta,names=names))
        a,b=np.asarray(P).T
        actual=np.delete(ranks,i,axis=1)
        post=(actual[:,b]-actual[:,a]).T[None]
        ac=graph(loss_matrix(q,post))
        co=shared(tag+'-restored-'+str(remove),q,post,ac)
        eq=graph(((q.sum(axis=1)>=0)&(post.sum(axis=2)<=0)))
        assert eq<=co<=ac
        strict=graph(((q.sum(axis=1)>=0)&(post.sum(axis=2)<0)))
        rows.append(dict(view=tag,omit=remove,held=who,equal=len(eq),strict=len(strict),common=len(co),across=len(ac)))
    return rows

def report(tag,remove,name,space,P,q,C,common,across,valid,cert):
    keep=list(map(int,np.flatnonzero(valid)))
    assert common<=across
    pos={v:i for i,v in enumerate(keep)}
    pairs=[P[i] for i in keep]
    equal=q[keep].sum(axis=1)>=0
    counts=C.sum(axis=0)
    contexts,masks=reference_masks(equal,pairs,counts.sum(axis=1),counts,'both')
    row=dict(view=tag,omit=remove,template=name,panel=space,eligible=len(keep),equal=int(equal.sum()))
    for label,edges in [('per',common),('across',across)]:
        E={(pos[i],pos[j]) for i,j in edges}
        size=len(keep)
        length=blocks.solve(O/'independent',pairs,E)['chosen']
        L=len(length)
        proof=IntegerProof(size,E)
        proof.rule_out([(proof.universe,L+1)])
        row[label+'_edges']=len(E)
        row[label+'_length']=L
        doc={'longest':length}
        for key,target in [('coverage',None),('conditional',L)]:
            allowed=np.ones(size,dtype=bool) if target is not None else equal
            chosen,t=optimize(size,E,masks,allowed,target)
            assert not any(i in chosen and j in chosen for i,j in E)
            assert (target is None and equal[chosen].all()) or len(chosen)==target
            value=min(sum((mask>>i)&1 for i in chosen)-int(any(i in chosen for i in risks))
                      for _,mask,risks in contexts)
            assert value==t
            proof.rule_out(([(proof.universe,L)] if target is not None else [])+[(mask,t+1) for mask in masks])
            row[label+'_'+key]=t
            doc[key]=chosen
        cert.append(dict(panel=space,template=name,mode=label,ids=keep,lists=doc))
        proof.partition.cache_clear()
    return row

def work(job):
    tag,remove=job
    raw,meta=extract(tag,remove)
    C,P,old,q,post,ids=compute(raw,meta)
    a,b=np.array(P).T
    m=len(meta['names'])
    g=q.shape[1]
    idtag=tag+str(remove)
    change=np.transpose(C[:,b,:]-C[:,a,:],(2,1,0))
    allfixed=[]
    extras=[]
    for d in range(-1,m):
        exclude=(a==d)|(b==d)
        def apply(X):
            Z=X.copy() if d<0 else X-change[d]
            Z[:,exclude,:]=1
            return Z
        valid=(ids[:,0]!=d)&(ids[:,1]!=d) if d>=0 else np.ones(len(ids),bool)
        allfixed.append(apply(np.concatenate((old[None],post[valid & (ids[:,2]<0)]))))
        extras.append((d,valid & (ids[:,2]>=0)))
    fixed=np.concatenate(allfixed)
    cert=[]
    rows=[]
    u=np.ones((1,g),dtype=np.int64)
    eye=np.eye(g,dtype=np.int64)
    for key,W in [('equal',u),('minus',np.vstack((u,1-eye))),('tilt',np.vstack((u,3+g*eye))),('axes',np.vstack((u,eye)))]:
        passes=W@q.T>=0
        hit=(fixed@W.T<=0)&passes.T
        union=graph(hit.any(axis=2))
        per=set().union(*(graph(h) for h in hit.transpose(2,0,1)))
        rows.append(report(tag,remove,'fixed',key,P,q,C,per,union,passes.any(axis=0),cert))
    union=graph(loss_matrix(q,fixed))
    per=shared(idtag,q,fixed,union)
    if not remove:
        ref=blocks.load_gzip(B/'templates'/(tag+'.simplex.json.gz'))
        assert P==ref['pairs'] and per==blocks.pair_keys(ref['results']['both']['shared']['witnesses'])
    rows.append(report(tag,remove,'fixed','simplex',P,q,C,per,union,np.ones(len(q),bool),cert))
    for d,mask in extras:
        extra=post[mask].copy()
        if d>=0:
            extra-=change[d]
            extra[:,(a==d)|(b==d),:]=1
        more=graph(loss_matrix(q,extra))
        per.update(shared(idtag,q,extra,more-per))
        union.update(more)
    rows.append(report(tag,remove,'exception','simplex',P,q,C,per,union,np.ones(len(q),bool),cert))
    validate=restored(tag,remove,raw,meta,C) if tag.startswith('cellular') else []
    (O/(idtag+'.json')).write_text(json.dumps(cert,separators=(',',':')),encoding='utf-8')
    write_rows(O/(idtag+'.csv'),rows)
    print('complete',idtag,flush=True)
    return rows,validate

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('inputs',type=Path)
    p.add_argument('workdir',type=Path)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--single',action='store_true')
    args=p.parse_args()
    I,O=args.inputs,args.workdir.resolve()
    jobs=[(tag,j) for tag in blocks.VIEWS for j in range(2 if tag.startswith('cellular') else 1)]
    if args.single: jobs=jobs[:1]
    if args.workers==1:
        results=list(map(work,jobs))
    else:
        import multiprocessing as mp
        with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('fork')) as pool:
            results=list(pool.map(work,jobs))
    write_rows(O/'views.csv',[r for rows,_ in results for r in rows])
    write_rows(O/'restore.csv',[r for _,rows in results for r in rows])

