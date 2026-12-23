"""Independent certificate checks for every panel, weight domain and failure rule."""
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
from hashlib import sha256
from struct import pack
from sys import argv
import argparse
from pathlib import Path

def digest(edges):
    return sha256(b''.join(pack('>II',a,b) for a,b in sorted(edges))).hexdigest()

def process(task):
    board,columns,expected,compare=task
    out=[]
    for space in ('simplex','near'):
        edge_set=None
        if compare:
            from strict import graphs
            rows=list(zip(*columns))
            names,tie_strict=graphs(rows,space,0)
            names2,five=graphs(rows,space,20)
            assert names==names2
            edge_set={'tie':tie_strict[:2],'strict':tie_strict[2:],'five_hundredths':five[:2]}
        prev=None
        for rule in ('tie','strict','five_hundredths'):
            row,I,F=expected[space,rule]
            n,_,i,f=independent.pair_graphs(columns,space,rule)
            assert n==int(row['eligible']) and i<=f
            assert len(i)==int(row['integer_edges']) and len(f)==int(row['fractional_edges'])
            if edge_set is not None:
                assert i==edge_set[rule][0] and f==edge_set[rule][1],(board,space,rule)
            if prev is not None:assert i<=prev[0] and f<=prev[1]
            prev=i,f
            a,na=independent.optimum_with_incumbent(n,i,I)
            b,nb=independent.optimum_with_incumbent(n,f,F)
            assert a==int(row['integer_list']) and b==int(row['fractional_list'])
            out.append((*board,space,rule,n,len(i),len(f),a,b,na,nb,digest(i),digest(f)))
    return out

def main():
    global independent
    import csv,gzip,json,multiprocessing
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--compare',action='store_true',help='Also rederive both primary graphs and compare complete edge identities.')
    args=parser.parse_args()
    argv[:]=[argv[0],'--inputs',str(args.inputs)]
    import independent
    root=Path(__file__).resolve().parent
    with gzip.open(root/'indices.json.gz','rt') as f:
        saved=json.load(f)
    records={}
    for row,(I,F) in zip(independent.table(root/'views.csv'),saved,strict=True):
        group=records.setdefault(independent.key(row),{})
        k=row['space'],row['rule']
        assert k not in group
        group[k]=row,I,F
    assert len(records)==8670 and all(len(r)==6 for r in records.values())
    all_keys,ranks=independent.read_inputs(set(records))
    assert set(all_keys)==set(records)
    tasks=[(k,ranks[k],records[k],args.compare) for k in records]
    start=monotonic()
    with args.output.open('w',newline='') as out, ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("fork")) as pool:
        w=csv.writer(out)
        w.writerow('tag dataset operation space rule eligible integer_edges fractional_edges integer_list fractional_list integer_nodes fractional_nodes integer_digest fractional_digest'.split())
        for k,ans in enumerate(pool.map(process,tasks,chunksize=3),1):
            w.writerows(ans)
            if k%100==0 or k==len(tasks):
                out.flush()
                print(k,ans[0][0],round(monotonic()-start,2),flush=True)
    print('Independently verified 104,040 optimal lists.', 'All edge sets match.' if args.compare else '')

if __name__=='__main__':
    assert __debug__
    main()
