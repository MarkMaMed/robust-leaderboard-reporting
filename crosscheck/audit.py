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
ARCHIVE = ROOT / 'census'
active = CDLL(str(QA / 'active.so')).feasible
active.argtypes = [c_int, c_int, POINTER(c_int)]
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
def active_check(g, forms):
    arr = (c_int * (g * len(forms)))(*(v for row in forms for v in row))
    return active(g, len(forms), arr)


def feasible(g, *rows):
    if any(max(row) < 0 for row in rows):
        return False
    forms = tuple(sorted({row for row in rows if min(row) < 0}))
    assert all(abs(x) <= 2048 for row in forms for x in row)
    return not forms or active_check(g, forms)


def pair_graphs(columns, space):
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
        if feasible(g, qualify, best):
            risk.append(len(profiles))
        profiles.append((options, qualify, best))

    integral, fractional = set(), set()
    for p, q in combinations(risk, 2):
        positions_p, qual_p, best_p = profiles[p]
        positions_q, qual_q, best_q = profiles[q]
        if not feasible(g, qual_p, qual_q, best_p, best_q):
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
        if not feasible(g, qual_p, qual_q, best_p, best_q, combined_best):
            continue
        fractional.add((p, q))
        if all(len(s) == 1 for s in pareto):
            integral.add((p, q))
        else:
            for pattern in product(*pareto):
                a, b = (project(tuple(-v for v in row)) for row in zip(*pattern))
                if feasible(g, qual_p, qual_q, a, b):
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


def check_census(all_cases, rows, witnesses):
    expected = {(board, space) for board in all_cases for space in ('near', 'simplex')}
    assert len(all_cases) == 8670
    assert len(rows) == len(witnesses) == len(expected)
    counts, histogram = defaultdict(Counter), defaultdict(Counter)
    fields = tuple(rows[0])[7:]
    for row, lists in zip(rows, witnesses):
        board, space = key(row), row['space']
        expected.remove((board, space))
        assert tuple(int(row[v]) for v in ('criteria','incumbents','incomplete_cases')) == all_cases[board]
        v = {f: int(row[f]) for f in fields}
        assert v['selected_pair_tests'] == v['eligible'] * (v['eligible'] - 1) // 2
        assert v['joint_tests'] == v['single_loss_directions'] * (v['single_loss_directions'] - 1) // 2
        assert v['fractional_only_edges'] == v['fractional_edges'] - v['integral_edges'] >= 0
        assert 0 <= v['fractional_list'] <= v['integral_list'] <= v['eligible']
        for mode, picked in zip(('integral', 'fractional'), lists):
            assert len(set(picked)) == len(picked) == v[mode + '_list'] <= v[mode + '_upper']
            assert all(0 <= i < v['eligible'] for i in picked)
        reduction = v['integral_list'] - v['fractional_list']
        histogram[space][reduction] += 1
        for tag in (board[0], 'all'):
            count = counts[tag, space]
            count.update(v)
            count['cases'] += 1
            count['extra'] += v['fractional_only_edges'] > 0
            count['shorter'] += v['integral_list'] > v['fractional_upper']
            count['unresolved'] += any(v[x + '_list'] != v[x + '_upper'] for x in ('integral', 'fractional'))
    assert not expected
    for row in table(ARCHIVE / 'totals.csv'):
        actual = counts.pop((row['tag'], row['space']))
        assert actual == Counter({k: int(v) for k, v in row.items() if k not in ('tag', 'space')})
        assert actual['unresolved'] == 0 and actual['shorter'] > 0
        if row['tag'] == 'all':
            print('Census', row['space'], dict(actual), 'list reductions',
                  sorted(histogram[row['space']].items()), flush=True)
    assert not counts


def main():
    sample = [key(row) for row in table(QA / 'sample.csv')]
    first_cases = {key(row) for row in table(ROOT / 'slices' / 'cases.csv')}
    assert len(set(sample)) == len(sample) == 24 and not set(sample) & first_cases
    all_cases, sampled_ranks = read_inputs(sample)
    rows = list(table(ARCHIVE / 'views.csv'))
    with gzip_open(ARCHIVE / 'indices.json.gz', 'rt') as file:
        witnesses = load(file)
    check_census(all_cases, rows, witnesses)

    archived = {(key(row), row['space']): (row, picked) for row, picked in zip(rows, witnesses)}
    with args.output.open('w', newline='') as file:
        columns = ('tag','dataset','operation','space','eligible','risk','integral_edges',
                   'fractional_edges','integral_max','fractional_max','integral_audit_nodes',
                   'fractional_audit_nodes')
        writer = DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for board in sample:
            for space in ('simplex', 'near'):
                row, (picked_i, picked_f) = archived[board, space]
                n, risk, integral, fractional = pair_graphs(sampled_ranks[board], space)
                assert n == int(row['eligible']), (board, space, n, row)
                assert risk == int(row['single_loss_directions']), (board, space, risk, row)
                assert len(integral) == int(row['integral_edges']), (board, space, len(integral), row)
                assert len(fractional) == int(row['fractional_edges']), (board, space, len(fractional), row)
                i, ni = optimum_with_incumbent(n, integral, picked_i)
                f, nf = optimum_with_incumbent(n, fractional, picked_f)
                assert i == int(row['integral_upper']) and f == int(row['fractional_upper']), (board, space, i, f, row)
                writer.writerow(dict(zip(columns, (*board, space, n, risk, len(integral), len(fractional), i, f, ni, nf))))
                file.flush()
                print(board, space, n, risk, len(integral), len(fractional), i, f, ni, nf, flush=True)


if __name__ == '__main__':
    assert __debug__
    main()

