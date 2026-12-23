"""Check every edge and exclude every nonedge in the pooled shared entrant graphs."""
from concurrent.futures import ProcessPoolExecutor
import argparse,csv,gzip,json,sys
from itertools import combinations
from pathlib import Path
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'entrant_certificate'))
from check import raw_ranks,view_model,separates,check_edge,TAGS,SPACES,transform,require

def run(task):
    tag,space,inputs,proofs,create=task
    if create:
        from build import integer_proposal
    file=proofs/f'{tag}.{space}.json.gz'
    if create:
        certificates=[]
    else:
        with gzip.open(file,'rt') as f:
            cursor=iter(json.load(f))
    label,size=tag.rsplit('_',1)
    ranks,names,_=raw_ranks(inputs/f'{label}_performance_top{size}.csv',tag)
    pairs,model=view_model(ranks,names,space)
    gaps,effect,qualify,loss,singleton,cuts,n,g,m=model
    with gzip.open(D.parent/'entrant'/file.name,'rt') as f:
        archive=json.load(f)
    require(pairs==archive['pairs'] and list(names)==archive['names'],'Direction set or ordering changed')
    edges={}
    answer=[]
    for policy in ['addition','both']:
        meta=archive['results'][policy]
        edges[policy]={check_edge(w,pairs,model,space,policy,'shared') for w in meta['witnesses']}
        require(len(edges[policy])==len(meta['witnesses'])==meta['edges'],'Witness coverage')
    require(edges['addition']<=edges['both'],'Lost an edge after adding options')
    for policy in ['addition','both']:
        graph=edges[policy]
        stats=Counter()
        for p,q in combinations(range(len(pairs)),2):
            if (p,q) in graph:continue
            stats['nonedges']+=1
            endpoints=set(pairs[p]+pairs[q])
            if policy=='both':stats['already_checked']+=1
            # Every no-exit nonedge for 'both' was already proved for 'addition'.
            moves=[0] if policy=='addition' else [1+i for i in range(m) if i not in endpoints]
            last=None
            for row in moves:
                if not (singleton[row,p] and singleton[row,q]):
                    stats['singleton_exclusions']+=1
                    continue
                mins,splits=cuts(p,q)
                s=transform(-gaps[row,p]-gaps[row,q]-mins.sum(axis=1)-splits,space)
                forms=np.stack([qualify[p],qualify[q],loss[row,p],loss[row,q],s])
                if create:
                    if last is None or not separates(forms,last):
                        last=integer_proposal(forms)
                    certificates.append([p,q,row,last])
                    values=last
                else:
                    a,b,c,values=next(cursor)
                    require((a,b,c)==(p,q,row),'Mismatched exclusion')
                require(separates(forms,values),'Invalid integer exclusion')
                stats['dual_exclusions']+=1
        pairs_count=len(pairs)*(len(pairs)-1)//2
        require(stats['nonedges']+len(graph)==pairs_count,'Missing pairs')
        answer.append(dict(tag=tag,space=space,policy=policy,pairs=pairs_count,
            integral_edges=len(graph),nonedges=stats['nonedges'],reused_entry_only=stats['already_checked'],
            screened=stats['singleton_exclusions'],separated=stats['dual_exclusions']))
    if create:
        with gzip.GzipFile(str(file),mode='wb',mtime=0) as f:
            f.write(json.dumps(certificates,separators=(',',':')).encode())
    else:require(next(cursor,None) is None,'Unused exclusions')
    return answer

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',required=True,type=Path)
    p.add_argument('--proofs',type=Path,default=D/'proofs')
    p.add_argument('--build',action='store_true')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.build:args.proofs.mkdir(parents=True,exist_ok=False)
    tasks=[(tag,space,args.inputs,args.proofs,args.build) for tag in TAGS for space in SPACES]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.output.open('w',newline='') as f:
        w=None
        for answer in pool.map(run,tasks):
            if w is None:
                w=csv.DictWriter(f,fieldnames=list(answer[0]))
                w.writeheader()
            for r in answer:
                print(*r.values(),flush=True)
                w.writerow(r)
            f.flush()
    print('All 48 pooled shared entrant graphs proved equal to their fractional relaxations.')
if __name__=='__main__':
    assert __debug__
    main()
