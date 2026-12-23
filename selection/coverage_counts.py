"""Check equal-weight coverage under each of four template policies."""
from selection import lex_value
import csv, json, sys
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
p=ArgumentParser()
for k in ('inputs','bundle','graphs','output'):
    p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args()
sys.path.insert(0,str(a.bundle/'blocks'))
import run as blocks
rows=[]
for tag in blocks.VIEWS:
    meta=json.loads((a.bundle/'results'/(tag+'.json')).read_text())
    family,top=tag.rsplit('_',1)
    raw=blocks.archived_ranks(a.inputs/f'{family}_performance_top{top}.csv',meta["names"],meta["criteria"],tag.startswith("genetic"))
    C=sum((r[...,None]>r[:,:,None,:]).sum(axis=0) for r in raw.values())
    _,P,_,qual,post,ids=blocks.forms(raw,meta,C,direct=False)
    q=qual.sum(axis=1)>=0
    doc=json.loads((a.graphs/f"{tag}_-1.json").read_text())
    base=blocks.load_gzip(a.bundle/'templates'/(tag+'.simplex.json.gz'))
    exception=blocks.load_gzip(a.bundle/"blocks/output"/(tag+".json.gz"))
    assert P==base['pairs']==exception['pairs']
    for key,common,upto in [('fixed',base['results']['addition']['shared'],len(meta['names'])),('exception',exception,len(ids))]:
        bad=(post[:upto].sum(axis=2)<=0).any(axis=0)&q
        for typ in ('common','across'):
            E=blocks.pair_keys(common['witnesses']) if typ=='common' else set(map(tuple,doc[key]['edges']))
            assert all((i,j) in E for i,j in __import__('itertools').combinations(map(int,np.flatnonzero(bad)),2) if np.any(((post[:upto,i,:].sum(axis=1)<=0)&(post[:upto,j,:].sum(axis=1)<=0))))
            v,coverage,c=lex_value(len(P),E,q,bad)
            target=len(common['chosen'] if key=='fixed' else common['result']['chosen']) if typ=='common' else len(doc[key]['selected'])
            assert target==v
            Q={i:j for j,i in enumerate(np.flatnonzero(q))}
            e=[(Q[i],Q[j]) for i,j in E if i in Q and j in Q]
            w,opt,_=lex_value(len(Q),e,q[q],bad[q])
            assert opt>=coverage and opt in (w-1,w)
            rows.append(dict(view=tag,template=key,readers=typ,length=v,direct=opt,among_longest=coverage))
with a.output.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
for key in ('fixed','exception'):
    for r in ('common','across'):
        print(key,r,[sum(x[z] for x in rows if x['template']==key and x['readers']==r) for z in ('length','direct','among_longest')])

