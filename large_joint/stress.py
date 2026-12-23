import argparse
import json
import math
from itertools import combinations, permutations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from core import vertices
from fractions import Fraction

TABLES = {'bbh': 6, 'mmlu': 4, 'openllm': 3}

def load(path, offset):
    table = pd.read_csv(path, sep='\t')
    name_column = table.columns[1]
    table = table.drop_duplicates(name_column, keep='first').sort_values(name_column)
    names = table[name_column].tolist()
    tasks = list(table.columns[offset:])
    values = table[tasks].to_numpy(float).T
    assert np.isfinite(values).all()
    if len(tasks)<4: raise ValueError("Four task groups require at least four tasks.")
    folds = [values[i::4] for i in range(4)]
    n = math.lcm(*(len(fold) for fold in folds))
    if n*(4*len(names)-3)>100000:
        raise ValueError("Four-group table exceeds the certified coefficient bound for this implementation.")
    counts = np.array([
        (fold[:, :, None] < fold[:, None, :]).sum(axis=0, dtype=np.int64) * (n // len(fold))
        for fold in folds
    ])
    return names, tasks, folds, n, counts

def candidate_index(counts, n):
    g, m, _ = counts.shape
    left, right = np.triu_indices(m, 1)
    active = {}
    eligible = vulnerable = 0
    for a, b in permutations(range(m), 2):
        diff = counts[:, b] - counts[:, a]
        qualifying = list(vertices(diff, n, 'simplex', Fraction(1, 4)))
        eligible += bool(qualifying)
        exposed = set()
        for weight in qualifying:
            contributions = weight @ diff
            target = int(contributions.sum())
            contributions[[a, b]] = -int(np.abs(contributions).sum() + 1)
            tail = np.partition(contributions, -2)[-2:]
            if tail.max() >= target:
                exposed.update((int(i),) for i in np.flatnonzero(contributions >= target))
            if tail.sum() >= target:
                exposed.update((int(left[i]), int(right[i]))
                               for i in np.flatnonzero(contributions[left] + contributions[right] >= target))
        vulnerable += bool(exposed)
        for drop in sorted(exposed):
            active.setdefault(drop, []).append((a, b))
    return eligible, vulnerable, active

from concurrent.futures import ThreadPoolExecutor
import subprocess

from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix


def exact_depth(entries, counts, n, executable):
    full = counts.sum(2)
    solutions = {}
    with subprocess.Popen([str(executable.resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, bufsize=1) as process:
        for drop, directions in entries:
            surviving = full - counts[:, :, drop].sum(2)
            a, b = np.asarray(directions).T
            cuts = np.stack((4 * (full[:, b] - full[:, a]).T - n,
                             (surviving[:, a] - surviving[:, b]).T), axis=1)
            lines = [' '.join(map(str, row)) for row in cuts.reshape(-1, 4)]
            process.stdin.write(str(len(directions)) + '\n' + '\n'.join(lines) + '\n')
            process.stdin.flush()
            reply = process.stdout.readline()
            if not reply:
                raise RuntimeError(f'depth executable failed for {drop}')
            depth, *weight = map(int, reply.split())
            solutions[drop] = dict(I=len(directions), J=depth, weights=weight)
        process.stdin.close()
        assert process.wait() == 0
    return solutions


def confirm_witnesses(events, folds, n):
    m = folds[0].shape[1]
    def rank_sums(keep):
        grouped = []
        for fold in folds:
            total = np.zeros(len(keep), dtype=np.int64)
            for case in fold[:, keep]:
                total += len(keep) - np.searchsorted(np.sort(case), case, side='right')
            grouped.append(total * (n // len(fold)))
        return np.array(grouped)

    before = rank_sums(list(range(m)))
    for drop, record in events.items():
        keep = [i for i in range(m) if i not in drop]
        original, remaining = before[:, keep], rank_sums(keep)
        w = record['weights']
        typ = np.int64 if 8 * n * m * sum(w) < 2**63 else object
        w = np.array(w, dtype=typ)
        assert min(w) >= 0 and max(w) > 0
        first, next_ = w @ original, w @ remaining
        qualifying = 4 * (first[None, :] - first[:, None]) >= n * w.sum()
        lost = (next_[None, :] - next_[:, None]) <= 0
        pairs = [(keep[a], keep[b]) for a, b in np.argwhere(qualifying & lost)]
        assert len(pairs) == record['J'], (drop, len(pairs), record['J'])
        record['pairs'] = pairs


def depth_jobs(active, counts, n, folds, executable, workers, cap):
    ds = sorted((drop for drop in active if len(drop) <= cap), key=lambda d: (-len(active[d]), d))
    bins = [[] for _ in range(workers)]
    load = [0] * workers
    for drop in ds:
        j = min(range(workers), key=load.__getitem__)
        bins[j].append((drop, active[drop]))
        load[j] += len(active[drop]) ** 3
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(exact_depth, entries, counts, n, executable) for entries in bins if entries]
        events = {drop: record for future in futures for drop, record in future.result().items()}
    return dict(sorted(events.items()))


def exposed(events, anchors):
    retained = set(anchors)
    return {drop: row['J'] for drop, row in events.items() if not retained.intersection(drop)}


def lex_greedy(events, m, budget, start=()):
    drops = list(events)
    depths = np.array([events[drop]['J'] for drop in drops], dtype=np.intp)
    owners = np.array([(drop + (m,))[:2] for drop in drops], dtype=np.intp).reshape(-1, 2)
    width = 1 + max(depths, default=0)
    anchors = set(start)
    live = ~np.isin(owners, tuple(anchors)).any(axis=1)
    for _ in range(budget - len(anchors)):
        gain = np.zeros((m + 1, width), dtype=np.intp)
        for col in range(2):
            np.add.at(gain, (owners[live, col], depths[live]), 1)
        best = max((i for i in range(m) if i not in anchors),
                   key=lambda i: tuple(gain[i, :0:-1]))
        anchors.add(best)
        live &= (owners != best).all(axis=1)
    return sorted(anchors)


def policy_score(events, anchors):
    return sorted(exposed(events, anchors).values(), reverse=True)


def threshold_graph(events, loss):
    forced = sorted(drop[0] for drop, row in events.items() if len(drop) == 1 and row['J'] > loss)
    pairs = sorted(drop for drop, row in events.items()
                   if len(drop) == 2 and row['J'] > loss and not set(drop).intersection(forced))
    return forced, pairs


def cover_candidate(events, m, budget, loss):
    forced, edges = threshold_graph(events, loss)
    if len(forced) > budget:
        return None
    if not edges:
        return forced + [i for i in range(m) if i not in forced][:budget - len(forced)]
    mat = np.zeros((len(edges), m), dtype=np.int8)
    mat[np.arange(len(edges))[:, None], np.array(edges)] = 1
    lo = np.zeros(m)
    lo[forced] = 1
    result = milp(np.ones(m), integrality=np.ones(m), bounds=Bounds(lo, np.ones(m)),
                  constraints=LinearConstraint(csr_matrix(mat), 1, np.inf),
                  options={'time_limit': 2.0, 'mip_rel_gap': 0.})
    if result.x is None:
        return None
    anchors = list(map(int, np.flatnonzero(result.x > .5)))
    if len(anchors) > budget:
        return None
    anchors += [i for i in range(m) if i not in anchors][:budget - len(anchors)]
    if max(policy_score(events, anchors), default=0) > loss: return None
    return sorted(anchors)


def clique_pack(edges, budget):
    adj = {}
    for a, b in edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    packing = []
    bound = 0
    for a in sorted(adj, key=lambda i: (len(adj[i]), i)):
        if a not in adj:
            continue
        clique = [a]
        neighborhood = set(adj[a])
        while neighborhood:
            b = min(neighborhood, key=lambda i: (-len(adj[i] & neighborhood), i))
            clique.append(b)
            neighborhood.intersection_update(adj[b])
        if len(clique) >= 2:
            packing.append(sorted(clique))
            bound += len(clique) - 1
        if bound > budget:
            return packing
        for u in clique:
            for v in adj.pop(u):
                adj[v].remove(u)
    return None


def cover_proof(edges, budget, limit=150000):
    steps = 0
    def branch(edges, budget):
        nonlocal steps
        steps += 1
        if steps > limit:
            raise TimeoutError
        if budget < 0:
            return {'cliques': []}
        if not edges:
            return None
        pack = clique_pack(edges, budget)
        if pack is not None:
            return {'cliques': pack}
        degree = {}
        for edge in edges:
            for u in edge:
                degree[u] = degree.get(u, 0) + 1
        a = max(degree, key=lambda u: (degree[u], -u))
        neighbors = sorted(v if u == a else u for u, v in edges if a in (u, v))
        child = branch([e for e in edges if a not in e], budget - 1)
        if child is None:
            return None
        other = branch([e for e in edges if not set(e).intersection(neighbors)], budget - len(neighbors))
        if other is None:
            return None
        return {'vertex': a, 'keep': child, 'exclude': other}
    try:
        return branch(edges, budget), steps
    except TimeoutError:
        return None, steps


def verify_proof(proof, edges, budget):
    if 'cliques' in proof:
        packing = proof['cliques']
        assert sum(map(len, packing)) == len({i for c in packing for i in c})
        assert all(e in edges for c in packing for e in combinations(c, 2))
        assert sum(len(c) - 1 for c in packing) > budget
        return 1
    a = proof['vertex']
    neighbors = {v if u == a else u for u, v in edges if a in (u, v)}
    assert neighbors
    return 1 + verify_proof(proof['keep'], {e for e in edges if a not in e}, budget - 1) + verify_proof(
        proof['exclude'], {e for e in edges if not set(e).intersection(neighbors)}, budget - len(neighbors))


def audit_policies(events, m, cap):
    start = perf_counter()
    events = {d: row for d, row in events.items() if len(d) <= cap}
    budget = m // 2
    greedy = lex_greedy(events, m, budget)
    seeded = min((lex_greedy(events, m, budget, (i,)) for i in range(m)),
                 key=lambda A: policy_score(events, A))
    anchors = min([greedy, seeded], key=lambda A: policy_score(events, A))
    upper = max(policy_score(events, anchors), default=0)
    lo, hi = 0, upper
    while lo < hi:
        mid = (lo + hi) // 2
        candidate = cover_candidate(events, m, budget, mid)
        if candidate is not None:
            anchors = candidate
            upper = max(policy_score(events, anchors), default=0)
            hi = upper
        else:
            lo = mid + 1
    proof = None
    lower = 0
    nodes = 0
    for bound in range(upper, 0, -1):
        forced, edges = threshold_graph(events, bound - 1)
        proof, used = cover_proof(edges, budget - len(forced))
        nodes += used
        if proof is not None:
            verify_proof(proof, set(edges), budget - len(forced))
            lower = bound
            proof = dict(forced=forced, edges=edges, tree=proof)
            break
    remaining = exposed(events, anchors)
    drop = max(remaining, key=remaining.__getitem__) if upper else None
    result = dict(cap=cap, budget=budget, active=len(events), max_I=max((r['I'] for r in events.values()), default=0),
                  unanchored_J=max((r['J'] for r in events.values()), default=0),
                  greedy=max(policy_score(events, greedy), default=0),
                  start1=min(max(policy_score(events, seeded), default=0), max(policy_score(events, greedy), default=0)),
                  lb=lower, ub=upper, proof_nodes=nodes,
                  forced=len(proof['forced']) if proof else 0, edges=len(proof['edges']) if proof else 0,
                  policies_s=perf_counter() - start)
    return result, dict(greedy_anchors=greedy, seeded_anchors=seeded, anchors=anchors, proof=proof, worst_drop=drop,
                        worst=events[drop] if drop else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('table', choices=list(TABLES))
    parser.add_argument('--root', type=Path, default=Path('inputs/bb'))
    parser.add_argument('--out', type=Path, default=Path('large_joint'))
    parser.add_argument('--cap', type=int, choices=[1, 2], default=2)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    tag = args.table
    start = perf_counter()
    names, tasks, folds, n, counts = load(args.root / (tag + '.tsv'), TABLES[tag])
    eligible, vulnerable, active = candidate_index(counts, n)
    indexed = perf_counter()
    stats = dict(table=tag, m=len(names), tasks=len(tasks), sizes=list(map(len, folds)), eligible=eligible,
                 vulnerable=vulnerable, index_s=indexed-start)
    print(stats, flush=True)
    events = depth_jobs(active, counts, n, folds, args.out / 'depth', args.workers, args.cap)
    solved = perf_counter()
    print(dict(table=tag, cap=args.cap, depth_s=solved-indexed, events=len(events)), flush=True)
    confirm_witnesses(events, folds, n)
    checked = perf_counter()
    stats.update(depth_s=solved-indexed, verify_s=checked-solved)
    output = args.out / f'{tag}_cap{args.cap}_depth.json'
    output.write_text(json.dumps(dict(metadata=stats, events=[dict(drop=d, **row) for d, row in events.items()])))
    summary = []
    for cap in range(1, args.cap + 1):
        metrics, details = audit_policies(events, len(names), cap)
        print(metrics, flush=True)
        summary.append(dict(**metrics, **details))
    output = args.out / f'{tag}_cap{args.cap}_summary.json'
    output.write_text(json.dumps(dict(metadata=stats, names=names, tasks=[tasks[i::4] for i in range(4)],
                                      policies=summary), indent=2))
