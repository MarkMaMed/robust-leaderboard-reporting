"""Rebuild both shared-entry graphs for the prerecorded non-first cases."""
from collections import Counter, defaultdict
from csv import DictReader, DictWriter
from ctypes import CDLL, POINTER, c_bool, c_int
from functools import lru_cache
from gzip import open as gzip_open
from itertools import combinations, permutations, product
from json import load
from pathlib import Path

QA = Path(__file__).resolve().parent
ROOT = QA.parent
import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--inputs', type=Path, default=ROOT/'replay-full'/'inputs')
parser.add_argument('--output', type=Path, default=QA/'recomputed.csv')
args = parser.parse_args()
ARCHIVE = QA
active = CDLL(str(QA / 'boundary.so')).feasible
active.argtypes = [c_int, c_int, POINTER(c_int), c_int]
active.restype = c_bool


def table(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        yield from DictReader(file)


def key(row):
    return tuple(row[field] for field in ('tag', 'dataset', 'operation'))


def read_inputs(sample):
    all_cases = {}
    sampled_ranks = {}
    for file in sorted(args.inputs.glob('*_performance_top*.csv')):
        tag = file.stem.replace('_performance_top', '_')
        raw = defaultdict(dict)
        method_set = set()
        criteria = None
        for row in table(file):
            if criteria is None:
                criteria = [column for column in row if column.startswith('Rank_')]
            board = (tag, row['DataSet'], row['op'])
            method = row['method']
            assert method not in raw[board]
            raw[board][method] = tuple(map(int, (row[column] for column in criteria)))
            method_set.add(method)
        methods = sorted(method_set - {'CPA'} if tag.startswith('genetic') else method_set)
        incomplete = sum(set(rows) != method_set for rows in raw.values())
        for board, rows in raw.items():
            if set(rows) != method_set:
                continue
            all_cases[board] = (len(criteria), len(methods), incomplete)
            if board in sample:
                columns = list(zip(*(rows[method] for method in methods)))
                rerank = []
                for values in columns:
                    sorted_values = sorted(values)
                    competition_rank = {value: sorted_values.index(value) + 1 for value in values}
                    rerank.append(tuple(competition_rank[value] for value in values))
                sampled_ranks[board] = tuple(rerank)
    assert set(sample) == set(sampled_ranks)
    return all_cases, sampled_ranks


@lru_cache(maxsize=150_000)
def active_check(g, forms, mask):
    arr = (c_int * (g * len(forms)))(*(v for row in forms for v in row))
    return active(g, len(forms), arr, mask)


def feasible(g, rule, *rows):
    # Keep qualification weak, apply the loss test to the remaining rows.
    open_at=1 if len(rows)==2 else 2
    strict=rule=='strict'
    margin=rule=='five_hundredths'
    forms=[]
    mask=0
    for index,row in enumerate(rows):
        loss=index>=open_at
        if loss and margin:
            threshold=(2 if index==4 else 1)*norm
            row=tuple(20*v-threshold for v in row)
        if max(row)<0 or (strict and loss and max(row)==0):return False
        if min(row)>0 or (min(row)==0 and not (loss and strict)):continue
        if loss and strict:mask|=1<<len(forms)
        forms.append(row)
    assert all(abs(x)<=18000 for row in forms for x in row)
    return not forms or active_check(g,tuple(forms),mask)


def pair_graphs(columns, space, rule):
    global norm
    norm=1 if space=="simplex" else 4*len(columns)
    g = len(columns)
    m = len(columns[0])
    vertices = (
        [[int(k == j) for k in range(g)] for j in range(g)]
        if space == 'simplex'
        else [[3 + g * int(k == j) for k in range(g)] for j in range(g)]
    )

    @lru_cache(maxsize=None)
    def project(row):
        return tuple(sum(a * b for a, b in zip(row, v)) for v in vertices)

    cuts = [sorted(set(column) | {0}) for column in columns]
    profiles = []
    risk = []
    for a, b in permutations(range(m), 2):
        before = tuple(column[b] - column[a] for column in columns)
        qualify = project(tuple(4 * x - 1 for x in before))
        if max(qualify) < 0:
            continue
        options = [
            tuple(column[b] + (column[b] > t) - column[a] - (column[a] > t) for t in faces)
            for column, faces in zip(columns, cuts)
        ]
        best = project(tuple(-min(choices) for choices in options))
        if feasible(g, rule, qualify, best):
            risk.append(len(profiles))
        profiles.append((options, qualify, best))

    integral, fractional = set(), set()
    for p, q in combinations(risk, 2):
        positions_p, qual_p, best_p = profiles[p]
        positions_q, qual_q, best_q = profiles[q]
        if not feasible(g, rule, qual_p, qual_q, best_p, best_q):
            continue
        pareto = []
        for a, b in zip(positions_p, positions_q):
            frontier = []
            for x, y in sorted(set(zip(a, b))):
                if not frontier or y < frontier[-1][1]:
                    frontier.append((x, y))
            assert (len(frontier) == 1 or
                    frontier[1] == (frontier[0][0] + 1, frontier[0][1] - 1) and len(frontier) == 2)
            pareto.append(frontier)
        # With a singleton or unit trade-off segment in each criterion, the
        # upward closure of their weighted sum is bounded by x, y and x+y.
        combined_best = project(tuple(-min(x + y for x, y in f) for f in pareto))
        if not feasible(g, rule, qual_p, qual_q, best_p, best_q, combined_best):
            continue
        fractional.add((p, q))
        if all(len(s) == 1 for s in pareto):
            integral.add((p, q))
        else:
            for pattern in product(*pareto):
                a, b = (project(tuple(-v for v in row)) for row in zip(*pattern))
                if feasible(g, rule, qual_p, qual_q, a, b):
                    integral.add((p, q))
                    break
    return len(profiles), len(risk), integral, fractional


def optimum_with_incumbent(n, edges, selection):
    picked = set(selection)
    assert len(picked) == len(selection) and picked <= set(range(n))
    assert not any(a in picked and b in picked for a, b in edges)
    conflicts = [0] * n
    for a, b in edges:
        conflicts[a] |= 1 << b
        conflicts[b] |= 1 << a

    # Solve a clique problem in the complement by greedy-color upper bounds.
    # Isolated vertices in the conflict graph occur in every maximum list.
    live = [i for i in range(n) if conflicts[i]]
    live.sort(key=lambda i: conflicts[i].bit_count())
    m = len(live)
    isolated = n - m
    assert isolated <= len(selection)
    compatible = [
        sum(1 << j for j, b in enumerate(live) if a != b and not (conflicts[a] >> b & 1))
        for a in live
    ]
    best = len(selection) - isolated
    nodes = 0

    def search(candidates, depth):
        nonlocal best, nodes
        nodes += 1
        if not candidates:
            best = max(best, depth)
            return
        order, bounds = [], []
        remaining, color = candidates, 0
        while remaining:
            allowable = remaining
            color += 1
            while allowable:
                bit = allowable & -allowable
                vertex = bit.bit_length() - 1
                order.append(vertex)
                bounds.append(color)
                remaining ^= bit
                allowable &= ~(compatible[vertex] | bit)
        for v, bound in reversed(list(zip(order, bounds))):
            if depth + bound <= best:
                return
            search(candidates & compatible[v], depth + 1)
            candidates ^= 1 << v

    search((1 << m) - 1, 0)
    return best + isolated, nodes



def main():
    sample=[key(r) for r in table(ROOT/'crosscheck'/'sample.csv')]
    assert len(set(sample))==24
    _,ranks=read_inputs(sample)
    with gzip_open(ARCHIVE/'indices.json.gz','rt') as f:
        saved=load(f)
    data={}
    for row,(I,F) in zip(table(ARCHIVE/'views.csv'),saved,strict=True):
        if key(row) in ranks:data[key(row),row['space'],row['rule']]=row,I,F
    assert len(data)==144
    with args.output.open('w',newline='') as out:
        fields=['tag','dataset','operation','space','rule','integer_edges','fractional_edges','integer_list','fractional_list']
        w=DictWriter(out,fieldnames=fields)
        w.writeheader()
        for (board,space,rule),(row,I,F) in data.items():
            n,_,i,f=pair_graphs(ranks[board],space,rule)
            assert n==int(row['eligible'])
            assert len(i)==int(row['integer_edges']) and len(f)==int(row['fractional_edges'])
            a,_=optimum_with_incumbent(n,i,I)
            b,_=optimum_with_incumbent(n,f,F)
            assert a==int(row['integer_list']) and b==int(row['fractional_list'])
            w.writerow({name:row[name] for name in fields})
    print('144 pairs of graphs, 288 maxima verified independently.')

if __name__=='__main__':
    assert __debug__
    main()
