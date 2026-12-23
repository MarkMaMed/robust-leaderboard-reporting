"""Exact fractional shared-cut conflict bound at a mean post-entry lead of -1/20."""
import argparse
from csv import DictWriter
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np


def model(ranks, names, core, nonedges, clip, simplex):
    n, g, m = ranks.shape
    pairs = list(permutations(range(m), 2))
    a,b = np.array(pairs).T
    C = core.matrix(ranks)
    contributions = (C[:, b, :] - C[:, a, :]).transpose(1,2,0)
    initial = contributions.sum(axis=1)
    surviving = np.asarray([initial, *(initial-contributions[:,i] for i in range(m))])
    adverse = -(ranks[:, :, a] > ranks[:, :, b]).sum(axis=0).T
    qualify = 4*initial-n
    worst = surviving+adverse[None]
    single = -20*worst-n
    possible = nonedges.singleton_possible(qualify, single, names, pairs)
    forms = [tuple(map(int,row)) for row in qualify]
    bases = [clip(simplex, row, 1<<g) for row in forms]
    return pairs,surviving,forms,bases,single,possible


def assess(ranks, args, core, nonedges, joint, answer, names, tag):
    n,g,m = ranks.shape
    simplex = [(tuple(int(i==j) for j in range(g)), ((1<<g)-1)^(1<<i)) for i in range(g)]
    clip=joint.clip
    pairs,surviving,forms,bases,single,possible=model(ranks,names,core,nonedges,clip,simplex)
    if answer is not None:
        # Independently rerank every surviving roster and explicitly insert
        # after the losing endpoint where this minimizes one direction.
        a,b=np.array(pairs).T
        totals=nonedges.rerank(ranks)
        direct=(totals[:,:,b]-totals[:,:,a]).transpose(0,2,1)
        assert np.array_equal(direct,surviving)
        x,y=ranks[:,:,a],ranks[:,:,b]
        cut=np.where(y<x,y,ranks.max(axis=2)[:,:,None])
        effect=((cut<y).sum(axis=0)-(cut<x).sum(axis=0)).T
        assert np.array_equal(-20*(direct+effect[None])-n,single)
    eligible=[i for i,P in enumerate(bases) if P]
    mask = [sum(1<<row for row in np.flatnonzero(possible[:,p]).tolist()) for p in range(len(pairs))]
    individual = sum(bool(mask[p]) for p in eligible)
    context_checks, pair_checks, sum_checks = 0,0,0

    def conflict(p,q):
        nonlocal context_checks,pair_checks,sum_checks
        overlap=mask[p]&mask[q]
        if not overlap:
            return False
        pair_checks+=1
        region=clip(bases[p],forms[q],1<<(g+1))
        if not region:
            return False
        minimum=None
        while overlap:
            bit=overlap&-overlap
            overlap^=bit
            row=bit.bit_length()-1
            context_checks+=1
            Q=clip(region,tuple(map(int,single[row,p])),1<<(g+2))
            if Q:
                Q=clip(Q,tuple(map(int,single[row,q])),1<<(g+3))
            if not Q:
                continue
            if minimum is None:
                minimum=nonedges.minimum_effect_sum(ranks,pairs[p],pairs[q])
            sum_checks+=1
            total=-20*(surviving[row,p]+surviving[row,q]+minimum)-2*n
            if clip(Q,tuple(map(int,total)),1<<(g+4)):
                return True
        return False

    if answer is None:
        edges = [(i,j) for i,j in combinations(range(len(eligible)),2)
                 if conflict(eligible[i],eligible[j])]
        print(tag, "graph", len(eligible), len(edges), flush=True)
        from one_correction import maxind
        local, greedy, nodes=maxind(len(eligible),edges)
        chosen=[eligible[i] for i in local]
        # Full edge optimization searches the relaxation. Only a lower bound
        # for the integral problem is reported.
        return dict(view=tag,cases=n,criteria=g,methods=m,eligible=len(eligible),
                    individually_risky=individual,relaxation_edges=len(edges),
                    length=len(chosen),greedy=greedy, search_nodes=nodes,
                    pair_checks=pair_checks, context_checks=context_checks, sum_checks=sum_checks,
                    selected=[[names[a],names[b]] for a,b in (pairs[i] for i in chosen)])
    lookup={(names[a],names[b]):i for i,(a,b) in enumerate(pairs)}
    chosen=[lookup[tuple(pair)] for pair in answer["selected"]]
    assert len(chosen)==len(set(chosen))==answer["length"]
    assert all(i in eligible for i in chosen)
    assert answer["eligible"]==len(eligible) and answer["individually_risky"]==individual
    assert all(not conflict(p,q) for p,q in combinations(chosen,2))
    return dict(view=tag,length=len(chosen),pair_checks=pair_checks,context_checks=context_checks,sum_checks=sum_checks)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("bundle","inputs","work"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--tags",nargs="+")
    args=parser.parse_args()
    sys.path[:0]=[str(args.bundle/"src"),str(args.bundle/"entrant")]
    import core
    import joint
    import nonedges

    digests=json.loads((args.bundle/"sources.json").read_text())
    results=[]
    args.work.mkdir(parents=True,exist_ok=True)
    for tag in args.tags or nonedges.TAGS:
        mark=monotonic()
        family,size=tag.rsplit("_",1)
        path=args.inputs/f"{family}_performance_top{size}.csv"
        fingerprint=sha256(path.read_bytes()).hexdigest()
        assert fingerprint==digests[f"inputs/{path.name}"]["sha256"]
        ranks,names,_=nonedges.raw_ranks(path,tag)
        with np.load(args.bundle/"results"/f"{tag}.npz") as frozen:
            assert np.array_equal(core.matrix(ranks), frozen["C"])
        target=args.work/f"{tag}.json"
        saved=json.loads(target.read_text()) if args.verify else None
        if saved:
            assert saved["input_sha256"]==fingerprint
        row=assess(ranks,args,core,nonedges,joint,saved,names,tag)
        if not args.verify:
            row["input_sha256"]=fingerprint
            target.write_text(json.dumps(row,separators=(",",":"))+"\n")
        results.append(row)
        print(tag,{k:v for k,v in row.items() if k not in ("selected","input_sha256")},round(monotonic()-mark,2),flush=True)
    print("total lower bound",sum(r["length"] for r in results),flush=True)
    if not args.verify:
        rows=[{k:v for k,v in row.items() if k not in ("selected","input_sha256")} for row in results]
        with (args.work/"summary.csv").open("w",newline="") as stream:
            writer=DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    main()
