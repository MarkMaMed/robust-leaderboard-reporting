"""Rebuild live-coverage denominators from the raw rankings and verify selected nonedges."""
from pathlib import Path
from collections import Counter
import argparse,json
import numpy as np
from equal_live import load
from nonedges import raw_ranks,rerank,verify_view
import nonedges
D=Path(__file__).resolve().parent

def main(inputs):
    cases=json.loads((D/'live_longest.json').read_text())
    selected={(r['tag'],r['space'],r['policy'],r['mode']):r for r in cases}
    assert len(selected)==96
    count=Counter()
    for tag in sorted({r['tag'] for r in cases}):
        name,suffix=tag.rsplit('_',1)
        ranks,names,incomplete=raw_ranks(inputs/f'{name}_performance_top{suffix}.csv',tag)
        n,g,m=ranks.shape
        sums=rerank(ranks)
        for domain in ('simplex','near'):
            for mode in ('common','separate'):
                rec=load(D/f'{tag}.{domain}.json.gz')
                A,B=np.asarray(rec['pairs']).T
                old=(sums[0,:,B]-sums[0,:,A]).sum(axis=1)
                eligible=np.flatnonzero(4*old>=n*g)
                for policy in ('addition','both'):
                    rs=selected[tag,domain,policy,mode]
                    I=rs['indices']
                    assert len(I)==len(set(I))==rs['length'] and len(eligible)==rs['equal']
                    qualifies=4*old>=n*g
                    rec['results'][policy].update(chosen=I,one=len(I))
                    masks=set()
                    best=len(I)+1
                    # A last-place entrant and one tied to each survivor realize
                    # every possible individual worst loss. On an independent list
                    # at most one loss can occur. In the separate graph two risky
                    # surviving directions would already be an edge.
                    for d in range(-1,m if policy=='both' else 0):
                        alive=(A!=d)&(B!=d)&qualifies
                        post=(sums[d+1,:,B]-sums[d+1,:,A]).sum(axis=1)
                        valid=(post>0)&alive
                        best=min(best,int(valid[I].sum()))
                        for j in range(m):
                            if j==d:continue
                            tied=(ranks[:,:,j,None]<ranks).sum(axis=(0,1))
                            v=alive&(post+tied[B]-tied[A]>0)
                            best=min(best,int(v[I].sum()))
                            valid&=v
                        # A risk-free release contributes a single lower quota.
                        # The remaining releases contribute one per vulnerable pair.
                        u=sum(1<<k for k,i in enumerate(range(len(old))) if alive[i])
                        lost=[k for k,i in enumerate(range(len(old))) if alive[i] and not valid[i]]
                        masks.update([u^(1<<k) for k in lost] or [u])
                    assert best==rs['minimum'],(tag,policy,mode,best,rs['minimum'])
                    assert sorted(v for v in masks if not any(u!=v and (v&u)==u for u in masks))==rs['quota_masks']
                def ignore_sum(rows):return original(rows[:4])
                original=nonedges.separation
                try:
                    if mode=='separate':nonedges.separation=ignore_sum
                    for row in verify_view(rec,tag,domain,ranks,names,incomplete,sums):
                        for k in ('certified_pairs','release_contexts','single_loss_exclusions','integer_separations'):count[k]+=row[k]
                finally:nonedges.separation=original
    print('Raw live verification passed',len(selected),count)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions required')
    parser=argparse.ArgumentParser()
    parser.add_argument('--inputs',type=Path,required=True)
    main(parser.parse_args().inputs)
