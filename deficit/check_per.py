"""Independent raw-rank check of fixed-template, common-reader selected lists."""
import argparse
from collections import defaultdict
from csv import DictReader, DictWriter
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from scipy.stats import rankdata


TAGS = tuple(
    f"{family}_{size}"
    for family in ("cellular_iid", "cellular_ood", "chemical_combo",
                   "chemical_single", "genetic_combo", "genetic_single")
    for size in (100, 5000)
)
DENOMINATORS = (1, 20)


def read_ranks(path, tag, meta):
    groups = defaultdict(dict)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = DictReader(stream)
        criteria = [field for field in reader.fieldnames if field.startswith("Rank_")]
        assert criteria == meta["criteria"]
        for row in reader:
            case = groups[row["DataSet"], row["op"]]
            assert row["method"] not in case
            case[row["method"]] = [int(row[key]) for key in criteria]
    observed = set().union(*(set(case) for case in groups.values()))
    methods = meta["names"]
    required = set(methods) | ({"CPA"} if tag.startswith("genetic") else set())
    assert observed == required
    array = np.array([[case[name] for name in methods] for case in groups.values()
                      if case.keys() == required], dtype=np.int64)
    assert array.shape == (meta["summary"]["n"], len(methods), len(criteria))
    assert np.all(array >= 1)
    return array


def roster_leads(raw):
    n,m,g = raw.shape
    original = rankdata(raw, method="min", axis=1).sum(axis=0).astype(np.int64)
    pairs = [(a,b) for a,b in permutations(range(m),2)
             if np.max(4*(original[b]-original[a])-n) >= 0]
    a,b = np.array(pairs).T
    qualify = 4*(original[b]-original[a])-n
    contexts, leads, alive = [], [], []
    for drop in range(-1,m):
        keep = [i for i in range(m) if i != drop]
        scores = raw[:,keep,:]
        rank = rankdata(scores, method="min", axis=1).sum(axis=0).astype(np.int64)
        surviving = (a != drop) & (b != drop)
        for template in [-1,*keep]:
            values = np.zeros((m,g), dtype=np.int64)
            if template == -1:
                values[keep] = rank
            else:
                # A copy ties with its template. Every strictly worse
                # incumbent gains one rank within that case and criterion.
                raw_template = raw[:,template:template+1,:]
                values[keep] = rank + (scores > raw_template).sum(axis=0)
                if template in (keep[0],keep[-1]):
                    augmented = np.concatenate((scores,raw_template), axis=1)
                    direct = rankdata(augmented,method="min",axis=1).sum(axis=0)
                    assert np.array_equal(values[keep],direct[:-1])
            contexts.append((drop,template))
            leads.append(values[b]-values[a])
            alive.append(surviving)
    return pairs,qualify,np.array(leads),np.array(alive),contexts


def lists_from_path(path):
    if path.is_dir():
        return {(tag,den): json.loads((path/f"{tag}-{den}.json").read_text())
                for tag in TAGS for den in DENOMINATORS}
    data=json.loads(path.read_text())
    return {(row["view"],row["denominator"]):row for row in data["lists"]}


def feasible_individually(q,h,alive):
    upper=max(int(np.abs(q).max()),int(np.abs(h).max()))
    assert 2*upper**2 < np.iinfo(np.int64).max
    possible=((q >= 0)[None] & (h >= 0)).any(axis=2)
    g=q.shape[1]
    for i in range(g):
        for j in range(g):
            first,last=q[:,i],q[:,j]
            crosses=(first>0)&(last<0)
            value=h[:,:,j]*first-h[:,:,i]*last
            possible |= crosses[None] & (value>=0)
    return possible & alive


def verify_graph(tag,den,pairs,q,leads,alive,contexts,saved,n,clip,proof_type):
    selected=saved["per"]
    assert [tuple(pair) for pair in saved["pairs"]] == pairs
    assert all(type(i)==int and 0<=i<len(pairs) for i in selected)
    assert len(set(selected))==len(selected) and selected
    assert len(contexts)==len(leads)==len(alive)
    if "n_cases" in saved:
        assert saved["n_cases"]==n
    h=-den*leads - (n if den==20 else 0)
    g=q.shape[1]
    individually=feasible_individually(q,h,alive)
    needed=range(len(pairs)) if proof_type else selected
    vertices=[i for i in needed if individually[:,i].any()]
    init=[(tuple(int(i==j) for j in range(g)), ((1<<g)-1)^(1<<i)) for i in range(g)]
    poly={p:clip(init,tuple(map(int,q[p])),1<<g) for p in vertices}
    for p in vertices:
        assert poly[p]
    masks={p:sum(1<<int(k) for k in np.flatnonzero(individually[:,p])) for p in vertices}
    is_selected=set(selected)
    pair_checks, context_checks = 0,0
    edges=set()
    for p,s in combinations(sorted(vertices),2):
        common=masks[p]&masks[s]
        if not common:
            continue
        pair_checks+=1
        jointly=clip(poly[p],tuple(map(int,q[s])),1<<(g+1))
        if not jointly:
            continue
        while common:
            bit=common&-common
            common^=bit
            row=bit.bit_length()-1
            context_checks+=1
            qa=clip(jointly,tuple(map(int,h[row,p])),1<<(g+2))
            if not qa:
                continue
            both=clip(qa,tuple(map(int,h[row,s])),1<<(g+3))
            if both:
                assert p not in is_selected or s not in is_selected, (
                    tag,den,pairs[p],pairs[s],contexts[row],both[0][0])
                assert proof_type
                edges.add((p,s))
                break
    nodes=None
    if proof_type:
        proof=proof_type(len(pairs),sorted(edges))
        nodes=proof.rule_out([(proof.universe,len(selected)+1)])
        proof.partition.cache_clear()
    return dict(view=tag,denominator=den,n_cases=n,eligible=len(pairs),
                length=len(selected),release_contexts=len(contexts),screened_pairs=pair_checks,
                clipped_contexts=context_checks,edges=len(edges) if proof_type else "",
                proof_nodes=nodes if proof_type else "")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("bundle","inputs","lists"):
        parser.add_argument("--"+flag,type=Path,required=True)
    parser.add_argument("--work",type=Path)
    parser.add_argument("--optimal",action="store_true")
    cli=parser.parse_args()
    sys.path[:0]=[str(cli.bundle),str(cli.bundle/"src")]
    from joint import clip
    if cli.optimal:
        from live.verify import IntegerProof
    else:
        IntegerProof=None
    wanted=lists_from_path(cli.lists)
    sources=json.loads((cli.bundle/"sources.json").read_text())
    reports=[]
    consolidated=[]
    for tag in TAGS:
        started=monotonic()
        stem,top=tag.rsplit("_",1)
        path=cli.inputs/f"{stem}_performance_top{top}.csv"
        digest=sha256(path.read_bytes()).hexdigest()
        assert digest==sources[f"inputs/{path.name}"]["sha256"]
        meta=json.loads((cli.bundle/"results"/f"{tag}.json").read_text())
        ranks=read_ranks(path,tag,meta)
        pairs,q,leads,alive,contexts=roster_leads(ranks)
        for den in DENOMINATORS:
            saved=wanted[tag,den]
            if "input_sha256" in saved:
                assert digest==saved["input_sha256"]
            report=verify_graph(tag,den,pairs,q,leads,alive,contexts,saved,len(ranks),clip,IntegerProof)
            reports.append(report)
            consolidated.append(dict(view=tag,denominator=den,n_cases=len(ranks),
                                     input_sha256=digest,pairs=pairs,per=saved["per"]))
            print(report,flush=True)
        print(tag, "elapsed", round(monotonic()-started,2),flush=True)
    for den in DENOMINATORS:
        data=[row for row in reports if row["denominator"]==den]
        print("total",den,sum(row["length"] for row in data),
              "clipped contexts",sum(row["clipped_contexts"] for row in data),flush=True)
    if cli.work:
        cli.work.mkdir(parents=True,exist_ok=True)
        with (cli.work/"summary.csv").open("w",newline="") as stream:
            writer=DictWriter(stream,fieldnames=list(reports[0]))
            writer.writeheader()
            writer.writerows(reports)
        (cli.work/"reader_lists.json").write_text(json.dumps({"lists":consolidated},separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
