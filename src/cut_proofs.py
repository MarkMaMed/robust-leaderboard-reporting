"""Compact finite optimality proofs for loss thresholds at half budgets."""
from pathlib import Path
import json
from itertools import combinations
import pandas as pd

def prove(edges,k):
    # Rule out a cover of size k by disjoint edges or exhaustive branching on an edge.
    if k<0:return {'packing':[]}
    matching=[];rest=set(edges)
    while rest:
        edge=min(rest,key=lambda e:(sum(len(set(e)&set(d))>0 for d in rest),e))
        matching.append(edge)
        rest={e for e in rest if not set(e)&set(edge)}
        if len(matching)>k:return {'packing':matching}
    assert edges
    u,v=max(edges,key=lambda e:sum(bool(set(e)&set(d)) for d in edges))
    return {'edge':[u,v],'children':[prove([e for e in edges if a not in e],k-1) for a in [u,v]]}

def check(proof,allowed,k):
    if 'packing' in proof:
        E=[tuple(i) for i in proof['packing']]
        assert all(e in allowed for e in E)
        assert len(E)>k and sum(map(len,E))==len(set().union(*(set(e) for e in E)))
        return 1
    e=tuple(proof['edge'])
    assert len(e)==2 and e in allowed and len(proof['children'])==2
    return 1+sum(check(child,[x for x in allowed if a not in x],k-1) for a,child in zip(e,proof['children']))

def run(tag,space,d,risk,events,row):
    names=json.load(open('results/'+tag+'.json'))['names'];m=len(names);k=m//2
    data={tuple(sorted(names.index(i) for i in e['drop'].split('|'))):e[risk] for e in events
        if e['tag']==tag and e['space']==space and e['d']<=d}
    assert len(data)==m+(d-1)*(m*(m-1)//2)
    def scores(S):return sorted((v for D,v in data.items() if not set(D)&set(S)),reverse=True)
    def greedy(start):
        live=set(start)
        while len(live)<k:
            # Minimize the descending list of still-exposed release losses.
            j=min((i for i in range(m) if i not in live),key=lambda i:scores(live|{i}))
            live.add(j)
        return max(scores(live),default=0)
    label='J' if risk=='joint' else 'I'
    best=int(row['half_'+label])
    A=sorted(names.index(i) for i in row[label+'anchors'].split('|'))
    assert len(A)==len(set(A))==k and max(scores(A),default=0)==best
    cert=dict(tag=tag,space=space,d=int(d),objective=label,upper_set=[names[i] for i in A],value=best)
    nodes=0
    if best>0:
        edges=sorted(e for e,v in data.items() if v>=best)
        forced={i for (i,) in [e for e in edges if len(e)==1]}
        pairs=[e for e in edges if not set(e)&forced]
        proof=prove(pairs,k-len(forced))
        nodes=check(json.loads(json.dumps(proof)),pairs,k-len(forced))
        cert.update(forced=sorted(forced),proof=proof)
    ones=[greedy([i]) for i in range(m)]
    out=dict(tag=tag,space=space,d=d,objective=label,budget=k,greedy=greedy([]),start1=min(ones),
             optimum=best,nodes=nodes,branch=int(nodes>1))
    assert out['greedy']>=out['start1']>=best
    return out,cert

if __name__=='__main__':
    events=json.load(open('results/joint.json'))
    rows=[];proofs=[]
    for row in pd.read_csv('results/limits.csv').to_dict('records'):
        for key in ('joint','individual'):
            r,proof=run(row['tag'],row['space'],row['d'],key,events,row)
            rows.append(r);proofs.append(proof)
    df=pd.DataFrame(rows);df.to_csv('results/depth_greedy.csv',index=False)
    Path('results/depth_proofs.json').write_text(json.dumps(proofs,indent=1))
    print(df.groupby(['space','d','objective']).sum(numeric_only=True).to_string())
