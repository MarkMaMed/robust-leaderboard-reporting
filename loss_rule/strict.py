"""Case-level sensitivity to strict and nonzero reversal sizes."""
from pathlib import Path
import sys
import csv
import argparse
import time
import gzip
import json
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations,permutations,product
from functools import lru_cache

BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE/'census'), str(BASE/'src')]
from run import VIEWS, SPACES, slices, axes, transform, cut_frontier, maximum
from joint import clip

def strict(poly,mask):
    # Every designated inequality must be strict somewhere on the closed region.
    for v,bits in poly:
        mask &= bits
        if not mask:return True
    return False

def graphs(rank,space,den):
    # den=0 means 0 margin, returning weak and strict versions simultaneously.
    # den>0 means the new lead <= -1/den.
    g=len(rank[0])
    scale,need=max(1,den),int(den>0)
    axis=axes(g)
    edges=[set(),set(),set(),set()]
    L1,L2,L3,L4,L5,L6,L7=(1<<(g+k) for k in range(7))
    names=[]
    active={}
    for a,b in permutations(range(len(rank)),2):
        z=tuple(y-x for x,y in zip(rank[a],rank[b]))
        h=transform(tuple(4*d-1 for d in z),space)
        if max(h)<0:continue
        index=len(names)
        names.append((a,b))
        e=transform(tuple(scale*(int(d<0)-d)-need for d in z),space)
        if max(e)<0:continue
        poly=clip(clip(axis,h,L1),e,L2)
        if poly:active[index]=(z,h,e,poly)
    for p,q in combinations(active,2):
        u,_,_,poly=active[p]
        v,h,e,_=active[q]
        region=clip(clip(poly,h,L3),e,L4)
        if not region:continue
        fr=cut_frontier(rank,names[p],names[q],g)
        pair=p,q
        if all(len(k)==1 for k in fr):
            edges[0].add(pair)
            edges[1].add(pair)
            if not den and strict(region,L2|L4):
                edges[2].add(pair)
                edges[3].add(pair)
            continue
        total=transform(tuple(scale*(-a-b-sum(k[0]))-2*need for a,b,k in zip(u,v,fr)),space)
        shared=clip(region,total,L5)
        if not shared:continue
        edges[1].add(pair)
        open_ok=not den and strict(shared,L2|L4|L5)
        if open_ok:edges[3].add(pair)
        for pattern in product(*fr):
            first=transform(tuple(-scale*(a+x)-need for a,(x,_) in zip(u,pattern)),space)
            second=transform(tuple(-scale*(b+y)-need for b,(_,y) in zip(v,pattern)),space)
            pure=clip(clip(shared,first,L6),second,L7)
            if pure:
                edges[0].add(pair)
                if not open_ok:break
                if strict(pure,L6|L7):
                    edges[2].add(pair)
                    break
    return names,edges

def work(args):
    board,rank,solver=args
    out=[]
    for space in SPACES:
        names,(wi,wf,si,sf)=graphs(rank,space,0)
        names2,(pi,pf,_,_)=graphs(rank,space,20)
        assert names==names2 and pi<=si<=wi and pf<=sf<=wf
        alive=len(names)
        for rule,i,f in [('tie',wi,wf),('strict',si,sf),('five_hundredths',pi,pf)]:
            assert i<=f
            I,a,au,ca=maximum(solver,alive,i,1000000)
            F,b,bu,cb=maximum(solver,alive,f,1000000)
            assert a==au and b==bu and b<=a
            out.append((dict(tag=board['tag'],dataset=board['dataset'],operation=board['operation'],
                space=space,rule=rule,eligible=alive,integer_edges=len(i),fractional_edges=len(f),
                excess=len(f-i),retained_excess=len((wf-wi)&(f-i)),integer_list=a,fractional_list=b,
                reduction=a-b,shorter=int(a>b)),I,F))
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--inputs',required=True,type=Path)
    p.add_argument('--solver',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    tasks=[]
    for family,count in VIEWS:
        for size in (100,5000):
            for entry,_,_,_,ranks,_ in slices(args.inputs/f'{family}_performance_top{size}.csv',family,size,count):
                tasks.append((entry,ranks,args.solver.resolve(strict=True)))
    assert len(tasks)==8670
    args.output.mkdir(exist_ok=True,parents=True)
    totals=defaultdict(Counter)
    ids=[]
    tic=time.monotonic()
    with (BASE/'census/views.csv').open() as f, (args.output/'views.csv').open('w',newline='') as o, ProcessPoolExecutor(max_workers=args.workers) as pool:
        previous=csv.DictReader(f)
        writer=None
        for k,results in enumerate(pool.map(work,tasks,chunksize=4),1):
            for r,I,F in results:
                if writer is None:
                    writer=csv.DictWriter(o,fieldnames=list(r))
                    writer.writeheader()
                if r['rule']=='tie':
                    ref=next(previous)
                    assert all(str(r[x])==ref[x.replace('integer','integral')] for x in ('tag','dataset','operation','space','eligible','integer_edges','fractional_edges','integer_list','fractional_list'))
                    initial=r['shorter']
                r['retained_shorter']=initial*r['shorter']
                for group in ('all',r['tag']):
                    c=totals[group,r['space'],r['rule']]
                    c.update({key:val for key,val in r.items() if isinstance(val,int)})
                    c['cases']+=1
                    c['any_excess']+=int(r['excess']>0)
                del r['retained_shorter']
                writer.writerow(r)
                ids.append((I,F))
            if k%100==0 or k==len(tasks):
                print(k,r['tag'],round(time.monotonic()-tic,1),flush=True)
                o.flush()
        assert next(previous,None) is None
    with (args.output/'totals.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['tag','space','rule',*next(iter(totals.values()))])
        w.writeheader()
        for (tag,space,rule),c in sorted(totals.items()):
            w.writerow(dict(tag=tag,space=space,rule=rule,**c))
            if tag=='all':print(space,rule,c)
    with gzip.GzipFile(str(args.output/'indices.json.gz'),mode='wb',mtime=0) as f:
        f.write(json.dumps(ids,separators=(',',':')).encode())

if __name__=='__main__':
    assert __debug__
    main()
