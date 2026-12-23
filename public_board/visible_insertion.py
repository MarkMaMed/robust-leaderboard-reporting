"""Audit the published post-hoc insertion into the 25 displayed rows, at equal weights."""
from pathlib import Path
from itertools import combinations, permutations, product
from fractions import Fraction
import csv, json, sys
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from one_correction import maxind

def competition(rows):
    return [[1+sum(z[j]<v for z in rows) for j,v in enumerate(row)] for row in rows]
def qualifying(rows):
    return [(i,j,sum(b)-sum(a)) for i,a in enumerate(rows) for j,b in enumerate(rows) if sum(b)-sum(a)>=2]
def possibilities(rows,p,q):
    a,b,_=p
    c,d,_=q
    live={(0,0):[]}
    for h in range(7):
        scores=[rows[i][h] for i in (a,b,c,d)]
        choices={}
        for k in [0,*scores]:
            x,y,z,w=[int(v>k) for v in scores]
            choices[y-x,w-z]=k
        live={(x+u,y+v):old+[k] for (x,y),old in live.items() for (u,v),k in choices.items()}
    return live
def audit(rows):
    # No score for the extra entry is used until the evaluation stage.
    assert len(rows)==25 and rows==competition(rows)
    claims=qualifying(rows)
    risky=[(a,b,g) for a,b,g in claims if g<=sum(x>y for x,y in zip(rows[a],rows[b]))]
    edges=[];proof=[]
    for i,j in combinations(range(len(risky)),2):
        p,q=risky[i],risky[j]
        for (x,y),ks in possibilities(rows,p,q).items():
            if x<=-p[2] and y<=-q[2]:
                edges.append((i,j))
                # A cut just after the k-th rank group realizes the contribution.
                after=competition(rows+[[Fraction(2*k+1,2) for k in ks]])
                for a,b,g in (p,q):
                    assert sum(after[b])<=sum(after[a])
                proof.append([i,j,ks])
                break
    chosen,greedy,calls=maxind(len(risky),edges)
    selected=sorted(set(claims)-set(risky)|{risky[i] for i in chosen})
    # Direct upper certificate on the fixed published table. At most one from each clique.
    groups=[[8,18,10,23],[0,1,2,5,6,9,16,17,26],[3,4,27,14,15],[19,20,7],[25,21],[24,12,13,22],[11]]
    assert sorted(sum(groups,[]))==list(range(len(risky)))
    assert all((i,j) in edges for group in groups for i,j in combinations(sorted(group),2))
    assert len(groups)==len(chosen)
    # Recheck membership of all 378 pairs using all cuts after 0..25 visible positions.
    for i,j in combinations(range(len(risky)),2):
        attainable={(risky[i][2],risky[j][2])}
        for h in range(7):
            deltas=set()
            for k in range(len(rows)+1):
                reranked=[v[h]+(v[h]>k) for v in rows]
                def step(t):
                    a,b,_=risky[t]
                    return reranked[b]-reranked[a]-rows[b][h]+rows[a][h]
                deltas.add((step(i),step(j)))
            attainable={(x+u,y+v) for x,y in attainable for u,v in deltas}
        assert any(max(x,y)<=0 for x,y in attainable)==((i,j) in edges)
    return dict(eligible=len(claims),safe=len(claims)-len(risky),one=len(selected),
                relaxed=len(claims)-len(risky)+int(bool(risky)),edges=len(edges),
                clique_partition=groups,risky=risky,selected=selected,witnesses=proof)
def main():
    d=Path(__file__).resolve().parent
    with (d/'lingshu_cell_arxiv_v1_table_b1_26.csv').open(encoding='utf-8-sig') as f:
        data=list(csv.DictReader(f))
    metrics=['DES','PDS','MAE','spearman_deg','spearman_lfc','AUPRC','pearson_delta']
    def scores(r):return [Fraction(r[m])*(1 if m=='MAE' else -1) for m in metrics]
    assert data[0]['team']=='Lingshu-Cell'
    inc=[scores(r) for r in data[1:]]
    pre=competition(inc)
    report=audit(pre)
    post=competition(inc+[scores(data[0])])
    assert post==[[int(r[m+'_rank']) for m in metrics] for r in data[1:]+data[:1]]
    report['names']=[r['team'] for r in data[1:]]
    report['realized_losses']=[[a,b,g,sum(post[b])-sum(post[a])] for a,b,g in qualifying(pre) if sum(post[b])<=sum(post[a])]
    report['small_losses']=[[a,b,1,sum(post[b])-sum(post[a])] for a,b in permutations(range(len(inc)),2) if sum(pre[b])-sum(pre[a])==1 and sum(post[b])<=sum(post[a])]
    print({k:v for k,v in report.items() if k not in ('risky','selected','names','witnesses')})
    print([(report['names'][a],report['names'][b],g) for a,b,g in report['risky']][:10])
    (d/'visible_insertion.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':main()
