"""One fixed entrant, two possibly different readers, one optional withdrawal."""
from pathlib import Path
import argparse, csv, gzip, hashlib, io, json, subprocess, sys
from itertools import combinations, permutations, product
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from collections import Counter, defaultdict
import numpy as np
parser=argparse.ArgumentParser(description=__doc__)
for opt in ("bundle","inputs","output"):
    parser.add_argument("--"+opt,required=True,type=lambda s:Path(s).resolve())
parser.add_argument("--workers",type=int,default=4)
cfg=parser.parse_args()
B,I,O=cfg.bundle,cfg.inputs,cfg.output
sys.path[:0]=[str(B),str(B/'src')]
from blocks.run import solve, archived_ranks, load_gzip, VIEWS, check_list
from core import matrix,domain

def dot(a,b):
    return sum(x*y for x,y in zip(a,b))
def corners(slack,weights):
    # Corners of the simplex cut by the old margin.
    pos=[];neg=[];out=[]
    for w in weights:
        value=dot(slack,w)
        if value>=0:out.append(w)
        if value>0:pos.append((value,w))
        if value<0:neg.append((-value,w))
    for (a,u),(b,v) in product(pos,neg):
        out.append(tuple(b*x+a*y for x,y in zip(u,v)))
    return out
def pack(w,v,cap,L,R,stats):
    # Need w.k <= L and v.k >= R. Equal coefficient pairs can be grouped.
    if L<0:return None
    if R<=0:return [0]*len(cap)
    groups=defaultdict(list)
    for j,(a,b,c) in enumerate(zip(w,v,cap)):
        if b and c:groups[a,b].append(j)
    keys=sorted(groups,key=lambda x:Fraction(x[0],x[1]))
    bounds=[sum(cap[j] for j in groups[key]) for key in keys]
    def search(lo,hi):
        stats["nodes"]+=1
        x=lo[:]
        budget=L-sum(a*m for (a,b),m in zip(keys,lo))
        need=R-sum(b*m for (a,b),m in zip(keys,lo))
        if budget<0:return None
        if need<=0:return x
        for i,(a,b) in enumerate(keys):
            k=min(hi[i]-lo[i],budget//a if a else hi[i]-lo[i])
            x[i]+=k
            budget-=a*k
            need-=b*k
            if need<=0:return x
            if x[i]<hi[i]:
                if budget*b<need*a:return None
                # Integer points split on the fractional greedy coordinate.
                stats["splits"]+=1
                mid=(hi[i]+lo[i])//2
                left=hi[:];left[i]=mid
                right=lo[:];right[i]=mid+1
                return search(lo,left) or search(right,hi)
        return None
    answer=search([0]*len(keys),bounds)
    if answer is not None:
        x=[0]*len(cap)
        for key,num in zip(keys,answer):
            for j in groups[key]:
                x[j]=min(cap[j],num)
                num-=x[j]
            assert num==0
        assert dot(w,x)<=L and dot(v,x)>=R
        return x
def capacity(raw,p,q):
    # Check whether the two separate minima are attained by a common cut.
    a,b,c,d=raw[:,:,list(p)+list(q)].transpose(2,0,1)
    u,v=(b<a),(d<c)
    joint=~(u|v)
    for cut in (a,b,c,d):
        joint |= ((b>cut).astype('i1')-(a>cut)==-u.astype('i1')) & ((d>cut).astype('i1')-(c>cut)==-v.astype('i1'))
    return (~joint).sum(axis=0).tolist()

def maxset(n,edges):
    selected=solve(O/"independent",range(n),edges)["chosen"]
    lines=[f"{n} {len(edges)} {len(selected)}"]+[f"{a} {b}" for a,b in sorted(edges)]+[" ".join(map(str,selected))]
    subprocess.run([O/'bound'],input='\n'.join(lines).encode(),check=True,capture_output=True)
    return selected
def one(task):
    tag,space=task
    meta=json.loads((B/"results"/(tag+".json")).read_text())
    family,top=tag.rsplit("_",1)
    raw=np.concatenate(list(archived_ranks(I/f"{family}_performance_top{top}.csv",meta["names"],meta["criteria"],tag.startswith("genetic")).values()))
    n,g,m=raw.shape
    C=matrix(raw)
    W=domain(g,space).tolist()
    allpairs=np.array(list(permutations(range(m),2)))
    a,b=allpairs.T
    changes=(C[:,b,:]-C[:,a,:]).transpose(1,2,0)
    old=changes.sum(axis=1)
    eligible=(((4*old-n)@np.array(W).T)>=0).any(axis=1)
    pairs,old,changes=[r[eligible] for r in (allpairs,old,changes)]
    pairs=pairs.tolist()
    stored=load_gzip(B/'entrant'/f"{tag}.{space}.json.gz")
    assert stored['pairs']==pairs
    original=old.tolist()
    vertices=[corners(row,W) for row in (4*old-n).tolist()]
    adverse=np.array([C[:,a,b] for a,b in pairs])
    caps={}
    shared={}
    separate=set()
    stats=Counter()
    records=[]
    for dep in range(-1,m):
        lower=(old-adverse-(changes[:,dep,:] if dep>=0 else 0)).tolist()
        choices={i:[(w,-dot(x,w)) for w in corners_i if dot(x,w)<=0]
                 for i,(x,corners_i) in enumerate(zip(lower,vertices)) if dep not in pairs[i]}
        possible=[i for i in choices if choices[i]]
        for i,j in combinations(possible,2):
            separate.add((i,j))
            if (i,j) in shared:continue
            stats["contexts"]+=1
            if (i,j) not in caps:caps[i,j]=capacity(raw,pairs[i],pairs[j])
            c=caps[i,j]
            for (u,L),(v,T) in product(choices[i],choices[j]):
                stats["corners"]+=1
                k=pack(u,v,c,L,dot(c,v)-T,stats)
                if k is None:continue
                assert all(4*dot(w,original[h])>=n*sum(w) for h,w in ((i,u),(j,v)))
                assert dot(u,lower[i])+dot(u,k)<=0 and dot(v,lower[j])+dot(v,c)-dot(v,k)<=0
                assert all(0<=x<=y for x,y in zip(k,c))
                shared[i,j]=[dep,u,v,k]
                break
        if dep in (-1,m-1):
            policy="addition" if dep==-1 else "both"
            shared0=stored["results"][policy]
            common={tuple(e[:2]) for e in shared0["witnesses"]}
            assert common<=shared.keys()<=separate
            x=maxset(len(pairs),shared.keys())
            y=maxset(len(pairs),separate)
            z=set(shared0["chosen"])
            contained=sum(a in z and b in z for a,b in shared)
            from_old={(i,j) for i,j in shared if i in z and j in z}
            order=sorted(z)
            inv={v:i for i,v in enumerate(order)}
            keep=maxset(len(z),{(inv[i],inv[j]) for i,j in from_old})
            row=dict(view=tag,space=space,update=policy,eligible=len(pairs),reader_edges=len(common),
                     union_edges=len(shared),independent_edges=len(separate),reader_length=len(z),
                     union_length=len(x),independent_length=len(y),union_on_stored=contained,
                     keep=len(keep),**{k:stats[k] for k in ("contexts","corners","nodes","splits")})
            records.append(row)
            data=dict(summary=row,pairs=pairs,union=[[i,j,*a] for (i,j),a in sorted(shared.items())],
                      separate=sorted(separate),union_list=x,separate_list=y,keep=[order[k] for k in keep])
            with (O/f"{tag}.{space}.{policy}.json.gz").open("wb") as fp,gzip.GzipFile(filename='',mode="wb",fileobj=fp,mtime=0) as stream:
                stream.write(json.dumps(data,separators=(',',':')).encode())
    return records

def test():
    from random import Random
    rng=Random(16)
    stats=Counter()
    for _ in range(2000):
        n=rng.randrange(1,7)
        u,v=([rng.randrange(11) for _ in range(n)] for _ in range(2))
        c=[rng.randrange(5) for _ in range(n)]
        l=rng.randrange(dot(u,c)+1); r=rng.randrange(dot(v,c)+1)
        result=pack(u,v,c,l,r,stats)
        truth=any(dot(u,k)<=l and dot(v,k)>=r for k in product(*(range(x+1) for x in c)))
        assert (result is not None)==truth
    print("2,000 exhaustive comparisons",stats)
if __name__=="__main__":
    test()
    group=defaultdict(list)
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        for rows in pool.map(one,product(VIEWS,("simplex","near"))):
            print(rows[-1],flush=True)
            for row in rows:group[row["space"],row["update"]].append(row)
    with (O/"views.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(row.keys()))
        writer.writeheader()
        for rows in group.values():writer.writerows(rows)
    with (O/"totals.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(row.keys())[1:])
        writer.writeheader()
        for (space,policy),rows in group.items():
            writer.writerow(dict(space=space,update=policy,**{key:sum(r[key] for r in rows) for key in list(row.keys())[3:]}))
