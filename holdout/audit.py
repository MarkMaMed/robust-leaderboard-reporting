"""Does a maximum report actually exceed the simultaneous loss cap on restoration?"""
from pathlib import Path
import argparse, csv, hashlib, io, json, gzip, contextlib, sys, subprocess
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=("freeze","evaluate"))
for option in ("bundle","inputs","output"):
    parser.add_argument("--"+option, required=True, type=lambda x: Path(x).resolve())
parser.add_argument("--workers",type=int,default=4)
cfg=parser.parse_args()
B,I,O=cfg.bundle,cfg.inputs,cfg.output
sys.path.insert(0,str(B/"blocks"))
import run as blocks
policies=("fixed","exception","separate")

def encode(value):
    return json.dumps(value,separators=(',',':'),sort_keys=True).encode()
def write(target,value):
    with target.open("wb") as stream, gzip.GzipFile(filename="",mode="wb",fileobj=stream,mtime=0) as gz:
        gz.write(encode(value))
def solve(size,edges):
    # Independent solver checks both the witness and upper bound.
    if not size:
        assert not edges
        return []
    result=blocks.solve(O/"independent",range(size),edges)
    x=result["chosen"]
    s=f"{size} {len(edges)} {len(x)}\n"+"".join(f"{a} {b}\n" for a,b in sorted(edges))+" ".join(map(str,x))+"\n"
    subprocess.run([O/"bound"],input=s.encode(),check=True,capture_output=True)
    return x
def induced(size,edges,a,b):
    removed={a,b}
    for u,v in edges:
        if u in (a,b): removed.add(v)
        if v in (a,b): removed.add(u)
    left=sorted(set(range(size))-removed)
    new={i:j for j,i in enumerate(left)}
    sub={(new[u],new[v]) for u,v in edges if u in new and v in new}
    return [a,b]+[left[i] for i in solve(len(left),sub)]
def read(view):
    meta=json.loads((B/"results"/(view+".json")).read_text())
    family,top=view.rsplit("_",1)
    raw=blocks.archived_ranks(I/f"{family}_performance_top{top}.csv",meta["names"],meta["criteria"],view.startswith("genetic"))
    return meta,raw
def edge_set(tag,qualify,post,edges):
    # Positives checked by direct dot products. The second pass enumerates
    # the original domains independently and checks every negative too.
    guard=(2*6**2*max(1,int(abs(qualify).max()))**2*max(1,int(abs(post).max())))**2
    assert guard<2**125
    work=O/(tag+".tmp")
    with contextlib.redirect_stdout(io.StringIO()):
        answer=blocks.invoke(O/"graph",work,qualify,post,edges)
        blocks.check_witnesses(answer,qualify,post)
        found=blocks.pair_keys(answer)
        blocks.invoke(O/"graph",work,qualify,post,edges,expected=found)
    return found

def freeze(case):
    view,idx=case
    meta,archive=read(view)
    names=meta["names"][:]
    entrant=names.pop(idx)
    tag=f"{view}_{idx:02d}"
    raw={k:np.delete(r,idx,axis=-1) for k,r in archive.items()}
    C=sum((r[...,None]>r[:,:,None,:]).sum(axis=0) for r in raw.values())
    _,pairs,old,qual,post,ids=blocks.forms(raw,dict(meta,names=names),C,direct=False)
    size=len(pairs)
    all_pairs=list(combinations(range(size),2))
    # Tying each trailing endpoint attains its individual minimum simultaneously
    # across criteria. This gives a necessary filter for all the other policies.
    lowest=post[[b for a,b in pairs],range(size)]
    assert np.array_equal(lowest,post.min(axis=0))
    independent=edge_set(tag,qual,lowest[None,:,:],all_pairs)
    constant=edge_set(tag,qual,post[:len(names)],sorted(independent))
    variable=edge_set(tag,qual,post,sorted(independent))
    assert constant<=variable<=independent
    record=dict(view=view,entrant=entrant,idx=idx,names=names,pairs=pairs,qual=qual.tolist())
    row=dict(view=view,entrant=entrant,directions=size)
    for policy,graph in zip(policies,(constant,variable,independent)):
        choice=solve(size,graph)
        record[policy]=dict(selected=choice,edges=sorted(graph))
        row[policy+"_length"]=len(choice)
    path=O/(tag+".json.gz")
    write(path,record)
    row["uncompressed_sha256"]=hashlib.sha256(encode(record)).hexdigest()
    return row

def evaluate(case):
    view,idx=case
    tag=f"{view}_{idx:02d}"
    path=O/(tag+".json.gz")
    s=blocks.load_gzip(path)
    with (O/"freeze.csv").open() as stream:
        record,=[r for r in csv.DictReader(stream) if r["view"]==view and r["entrant"]==s["entrant"]]
    assert hashlib.sha256(encode(s)).hexdigest()==record["uncompressed_sha256"]
    meta,archive=read(view)
    assert meta["names"][idx]==s["entrant"]
    old=np.asarray(s["qual"])
    original=sum((r[...,None]>r[:,:,None,:]).sum(axis=(0,3)) for r in archive.values())
    restored=np.delete(original,idx,axis=1)
    post=np.array([restored[:,b]-restored[:,a] for a,b in s["pairs"]])
    n=len(post)
    actual=edge_set(tag,old,post[None,:,:],list(combinations(range(n),2)))
    with (B/"reentry/rosters.csv").open() as f:
        check,=[r for r in csv.DictReader(f) if (r['view'],r['entrant'],r['space'],r['margin'],r['rule'],r['update_cap'])==
            (view,s['entrant'],"simplex","1/4","weak","entry_only")]
    assert len(actual)==int(check["simultaneous_pairs"])
    row=dict(view=view,entrant=s["entrant"],eligible=n,observed=len(actual),affected=int(bool(actual)))
    cert=dict(actual=sorted(actual))
    for policy in policies:
        graph={tuple(edge) for edge in s[policy]["edges"]}
        choice=set(s[policy]["selected"])
        blocks.check_list(s["pairs"],graph,choice)
        failed=sum(a in choice and b in choice for a,b in actual)
        forbidden=actual-graph
        repaired=solve(n,graph|actual) if failed else sorted(choice)
        assert not any(a in repaired and b in repaired for a,b in actual)
        forced={}
        for a,b in sorted(forbidden):
            candidate=induced(n,graph,a,b)
            assert a in candidate and b in candidate and len(candidate)<=len(choice)
            blocks.check_list(s["pairs"],graph,candidate)
            forced[f"{a},{b}"]=candidate
        reachable=sum(len(x)==len(choice) for x in forced.values())
        cert[policy]=dict(augmented=repaired,forced=forced)
        for key,value in dict(length=len(choice),edges=len(graph),detected=len(actual)-len(forbidden),
            exposed_pairs=failed,exposed_rosters=int(failed>0),possible_pairs=reachable,
            possible_rosters=int(reachable>0),inevitable=int(len(repaired)<len(choice)),
            length_cost=len(choice)-len(repaired)).items():
            row[policy+"_"+key]=value
        assert int(len(repaired)<len(choice))<=int(failed>0)<=int(reachable>0)
    assert actual<=set(map(tuple,s["separate"]["edges"]))
    write(O/(tag+".answer.json.gz"),cert)
    return row

def main():
    tasks=[(view,i) for view in blocks.VIEWS for i,_ in enumerate(json.loads((B/"results"/(view+".json")).read_text())["names"])]
    assert len(tasks)==142
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        rows=[]
        for result in pool.map(freeze if cfg.mode=="freeze" else evaluate,tasks):
            print(result,flush=True)
            rows.append(result)
    with (O/(cfg.mode+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Totals",{k:sum(r[k] for r in rows) for k in rows[0] if isinstance(rows[0][k],int)})
if __name__=="__main__":
    main()
