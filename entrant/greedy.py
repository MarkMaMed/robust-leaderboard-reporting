"""A posteriori approximation certificates for minimum-degree greedy."""
from itertools import combinations
from pathlib import Path
import json,csv,gzip
D=Path(__file__).resolve().parent
R=D.parent/'results'
def certify(n,records):
    nbr=[set() for i in range(n)]
    for a,b,*_ in records:
        nbr[a].add(b);nbr[b].add(a)
    def kmin(x,S):return (len(nbr[x]&S),x)
    S=set(range(n))
    blocks=[];chosen=[]
    while S:
        u=min(S,key=lambda x:kmin(x,S))
        chosen.append(u)
        block={u}|(nbr[u]&S)
        blocks.append(block)
        S-=block
    def cover(A,method):
        S=A.copy()
        groups=[]
        while S:
            choices=S.copy()
            group=[]
            while choices:
                if method==0:
                    u=min(choices,key=lambda x:(-len(nbr[x]&choices),x))
                elif method==1:
                    u=min(choices,key=lambda x:kmin(x,S))
                else:
                    u=min(choices,key=lambda x:(len(nbr[x]&S),-len(nbr[x]&choices),x))
                group.append(u)
                S.remove(u)
                choices.intersection_update(nbr[u])
            groups.append(group)
        return groups
    A=set(range(n))
    partitions=[cover(A,i) for i in range(3)]
    local=[row for block in blocks for row in cover(block,0)]
    upper=min([local,*partitions],key=len)
    assert all(u not in nbr[v] for u,v in combinations(chosen,2))
    assert sorted(i for group in upper for i in group)==list(range(n))
    assert all(u in nbr[v] for group in upper for u,v in combinations(group,2))
    return chosen,upper,len(local)
def audit():
    W=json.loads((R/'one_correction.json').read_text())
    summary=list(csv.DictReader((R/'one_correction.csv').open()))
    output=[]
    for w,s in zip(W,summary,strict=True):
        tag,space=w['tag'],w['space']
        assert tag==s['tag'] and space==s['space']
        with gzip.open(D/f'{tag}.{space}.json.gz','rt') as stream:rec=json.load(stream)
        for name in ['withdrawals','addition','both']:
            if name=='withdrawals':
                edges=w['shared_edges']
                saved={u:int(s[k]) for u,k in [('eligible','eligible'),('greedy','greedy'),('one','exact')]}
            else:
                saved=rec['results'][name]
                edges=saved['witnesses']
            chosen,cover,local=certify(saved['eligible'],edges)
            assert len(chosen)==saved['greedy']<=saved['one']<=len(cover)
            output.append(dict(tag=tag,space=space,policy=name,greedy=len(chosen),optimum=saved['one'],
                           upper=len(cover),block_upper=local,chosen=chosen,cliques=cover))
    assert len(output)==72
    for space in ('simplex','near'):
        for mode in ('withdrawals','addition','both'):
            x=[u for u in output if u['space']==space and u['policy']==mode]
            print(space,mode,{k:sum(r[k] for r in x) for k in ('greedy','optimum','upper','block_upper')})
    (D/'greedy.json').write_text(json.dumps(output,separators=(',',':'))+'\n')
if __name__=='__main__':audit()
