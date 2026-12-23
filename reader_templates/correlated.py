"""Across-reader changes with an entrant constrained to observed templates.
Only aggregate rankings. Use python -B to avoid bytecode in the archive.
"""
from pathlib import Path
import sys, csv, json, subprocess, argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np

if not __debug__:
    raise RuntimeError("Run the correlated-template checks with Python assertions enabled")

def prepare(bundle,inputs,out):
    global B,I,O,blocks
    B,I,O=bundle,inputs,out
    sys.path.insert(0,str(B/'blocks'))
    import run as blocks

def solve(n,E):
    x=blocks.solve(O/"independent",range(n),E)["chosen"]
    assert len(set(x))==len(x) and set(x)<=set(range(n)) and all(i not in x or j not in x for i,j in E)
    inp=f"{n} {len(E)} {len(x)}\n"+"".join(f"{a} {b}\n" for a,b in sorted(E))+" ".join(map(str,x))+"\n"
    subprocess.run([O/"bound"],input=inp.encode(),check=True,capture_output=True)
    return x

def loss_matrix(q,rows):
    # For each original claim solve a linear minimization over its clipped simplex.
    # Check both the generator and ratio characterizations on *all* profiles.
    assert q.dtype==rows.dtype==np.int64
    if not q.size or not (q >= 0).any(axis=1).all():
        raise ValueError("Expected a nonempty qualification set for each comparison")
    assert int(abs(q).max())*int(abs(rows).max())*2<2**62
    loss=np.empty(rows.shape[:2],bool)
    for i,a in enumerate(q):
        b=rows[:,i,:]
        h=(b[:,a>=0]<=0).any(axis=1)
        hi,lo=np.flatnonzero(a>0),np.flatnonzero(a<0)
        if len(hi) and len(lo):
            h|=(b[:,lo,None]*a[hi] <= b[:,None,hi]*a[lo,None]).any(axis=(1,2))
        # Alternative: select best ratios for a>0 and a<0 with exact products.
        high=low=None
        for j,t in enumerate(a):
            if t==0: continue
            if t>0:
                high=np.full(len(b),j) if high is None else np.where(
                    b[:,j]*a[high]<b[np.arange(len(b)),high]*t,j,high)
            else:
                low=np.full(len(b),j) if low is None else np.where(
                    b[:,j]*a[low]>b[np.arange(len(b)),low]*t,j,low)
        g=(b[:,a>=0]<=0).any(axis=1)
        if high is not None and low is not None:
            g|=b[np.arange(len(b)),low]*a[high]<=b[np.arange(len(b)),high]*a[low]
        assert np.array_equal(g,h)
        loss[:,i]=h
    return loss

def graph(mask):
    return {e for r in mask for e in combinations(map(int,np.flatnonzero(r)),2)}

def do(task):
    tag,held=task
    meta=json.loads((B/"results"/(tag+".json")).read_text(encoding="utf-8"))
    stem,top=tag.rsplit('_',1)
    raw=blocks.archived_ranks(I/f"{stem}_performance_top{top}.csv",meta["names"],meta["criteria"],tag.startswith("genetic"))
    base=list(meta["names"])
    label=""
    if held>=0:
        label=base.pop(held)
        observed=np.delete(sum((r[...,None]>r[:,:,None,:]).sum(axis=(0,3)) for r in raw.values()),held,axis=1)
        raw={k:np.delete(r,held,axis=2) for k,r in raw.items()}
    C=sum((r[...,None]>r[:,:,None,:]).sum(axis=0) for r in raw.values())
    n,P,old,q,post,ids=blocks.forms(raw,dict(meta,names=base),C,direct=False)
    hit=loss_matrix(q,post)
    size=len(P)
    row=dict(view=tag,entrant=label,eligible=size,profiles=len(post))
    doc={}
    for name,l in [('fixed',len(base)),('exception',len(ids))]:
        E=graph(hit[:l])
        x=solve(size,E)
        assert all(hit[:l,x].sum(axis=1)<=1)
        row[name+'_edges']=len(E)
        row[name+'_length']=len(x)
        doc[name]=dict(selected=x,edges=sorted(E))
    if held==-1:
        ref=blocks.load_gzip(B/"blocks/output"/(tag+".json.gz"))
        assert P==ref['pairs'] and list(map(list,ids))==ref["profiles"]
        assert blocks.pair_keys(ref["witnesses"])<=E
        t=blocks.load_gzip(B/"templates"/(tag+".simplex.json.gz"))["results"]["addition"]["shared"]
        assert blocks.pair_keys(t["witnesses"])<=set(map(tuple,doc["fixed"]["edges"]))
        with (B/'blocks/output/views.csv').open(newline="", encoding="utf-8") as f:
            r,=[r for r in csv.DictReader(f) if r["view"]==tag]
        for name in doc:
            row[name+'_common']=int(r[name+'_max'])
    else:
        Z=np.array([observed[:,b]-observed[:,a] for a,b in P])[None,:,:]
        actual=graph(loss_matrix(q,Z))
        row["observed"]=len(actual)
        row["affected"]=int(bool(actual))
        for name in doc:
            chosen=doc[name]["selected"]
            row[name+"_captured"]=len(actual&set(map(tuple,doc[name]["edges"])))
            row[name+"_exposed"]=sum(a in chosen and b in chosen for a,b in actual)
            row[name+"_violations"]=int(row[name+"_exposed"]>0)
        doc["actual"]=sorted(actual)
    (O/f"{tag}_{held}.json").write_text(json.dumps(doc,separators=(',',':')), encoding="utf-8")
    return row

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ["bundle","inputs","output"]:p.add_argument("--"+arg,required=True,type=lambda x:Path(x).resolve())
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    prepare(a.bundle,a.inputs,a.output)
    O.mkdir(exist_ok=True,parents=True)
    for src in ['templates/independent','blocks/bound']:
        subprocess.run(["g++","-O3","-std=c++17",B/(src+".cpp"),"-o",O/Path(src).name],check=True)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=prepare,initargs=(B,I,O)) as ex:
        for file,jobs in [('all',[(tag,-1) for tag in blocks.VIEWS]),('held',[(tag,i) for tag in blocks.VIEWS for i in range(len(json.loads((B/'results'/(tag+'.json')).read_text(encoding='utf-8'))['names']))])]:
            rows=list(ex.map(do,jobs))
            with (O/(file+'.csv')).open('w', newline='', encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            print(file,len(rows),{k:sum(r[k] for r in rows) for k in list(rows[0])[2:]},flush=True)
