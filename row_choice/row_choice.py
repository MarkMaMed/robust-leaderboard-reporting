"""Reproduce the BenchBench MMLU row-choice sensitivity on a copied exact solver."""

import argparse
from collections import Counter
import hashlib
import json
import math
from itertools import combinations
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value, *, indent=2):
    path.write_text(json.dumps(value, ensure_ascii=True, indent=indent) + '\n', encoding='utf-8')


def read_rows(path):
    table = pd.read_csv(path, sep='\t')
    metadata = ['Unnamed: 0', 'model_name', 'split_name', 'average_score']
    assert list(table.columns[:4]) == metadata
    tasks = list(table.columns[4:])
    assert len(tasks) == 57
    assert all(task.startswith('harness|hendrycksTest-') and task.endswith('|5') for task in tasks)
    assert table['model_name'].notna().all()
    assert np.isfinite(table[tasks].to_numpy(float)).all()
    assert table[metadata[0]].tolist() == list(range(len(table)))
    maximum_difference = float(np.max(np.abs(table['average_score'] - table[tasks].mean(axis=1))))
    assert maximum_difference < 1e-12
    groups = table.groupby('model_name', sort=True)
    repeated, conflicts = {}, set()
    for name, group in groups:
        if len(group) == 1:
            continue
        vectors = group[tasks]
        distinct = len(vectors.drop_duplicates())
        if distinct > 1:
            conflicts.add(name)
        repeated[name] = dict(
            row_indices=group.index.tolist(), split_names=group['split_name'].tolist(),
            distinct_task_vectors=distinct,
            changed_task_values_first_to_last=int((vectors.iloc[0] != vectors.iloc[-1]).sum()),
        )
    first = table.drop_duplicates('model_name', keep='first').set_index('model_name').sort_index()
    last = table.drop_duplicates('model_name', keep='last').set_index('model_name').sort_index()
    clean = first.drop(index=sorted(conflicts))
    assert clean[tasks].equals(last.loc[clean.index, tasks])
    scores_first, scores_last = first[tasks].to_numpy(float), last[tasks].to_numpy(float)
    assert sum(np.any(scores_first != scores_last, axis=1)) == len(conflicts)
    pair_a, pair_b = np.triu_indices(len(first), 1)
    signs_first = np.sign(scores_first[pair_a] - scores_first[pair_b])
    signs_last = np.sign(scores_last[pair_a] - scores_last[pair_b])
    order_changes = signs_first != signs_last
    facts = dict(
        source_sha256=sha256(path), rows=len(table), names=len(groups), metadata_columns=metadata,
        metadata_unnamed_column_in_raw_tsv=path.read_bytes().startswith(b'\t'), task_columns=len(tasks),
        task_folds=[tasks[i::4] for i in range(4)],
        method_name_prefixes=dict(sorted(Counter(n.partition('_')[0] + '_' for n in first.index).items())),
        distinct_splits=table['split_name'].nunique(), average_score_descending=bool(table['average_score'].is_monotonic_decreasing),
        max_difference_average_vs_unweighted_task_mean=maximum_difference,
        repeated_names=len(repeated), extra_rows=len(table) - len(groups), conflicting_names=len(conflicts),
        identical_task_vector_repeats=len(repeated) - len(conflicts), repeated_name_details=repeated,
        changed_values_first_to_last=int(np.count_nonzero(scores_first != scores_last)),
        changed_pair_task_orderings_first_to_last=int(order_changes.sum()),
        changed_unordered_pairs_first_to_last=int(order_changes.any(axis=1).sum()),
    )
    return tasks, {'first': first, 'last': last, 'drop_conflicts': clean}, facts


def counts_for_roster(table, tasks):
    scores = table[tasks].to_numpy(float).T
    folds = [scores[i::4] for i in range(4)]
    n = math.lcm(*(len(fold) for fold in folds))
    counts = np.array([
        (fold[:, :, None] < fold[:, None, :]).sum(axis=0) * (n // len(fold))
        for fold in folds
    ])
    return folds, n, counts


def check_index(counts, n, eligible, active):
    """Reverse clipping from check_index.py, for an already selected roster."""
    totals = counts.sum(2)
    full = 4 * (totals[:, None, :] - totals[:, :, None]) - n
    a, b = np.nonzero((full >= 0).any(axis=0))
    assert len(a) == eligible
    f = full[:, a, b]
    m = counts.shape[1]
    observed = set()
    for size in (1, 2):
        for drop in combinations(range(m), size):
            stay = totals - counts[:, :, drop].sum(2)
            h = stay[:, b] - stay[:, a]
            ok = ((h <= 0) & (f >= 0)).any(axis=0)
            for i, j in combinations(range(len(counts)), 2):
                cross = f[i] * h[j] - f[j] * h[i]
                ok |= ((h[i] < 0) & (h[j] > 0) & (cross >= 0))
                ok |= ((h[j] < 0) & (h[i] > 0) & (cross <= 0))
            for removed in drop:
                ok &= (a != removed) & (b != removed)
            found = list(zip(a[ok], b[ok]))
            assert found == active.get(drop, []), (drop, len(found), len(active.get(drop, [])))
            if found:
                observed.add(drop)
    assert observed == set(active)


def evaluate(stress, events, anchors, names):
    exposed = stress.exposed(events, anchors)
    upper = max(exposed.values(), default=0)
    worst = next((drop for drop, depth in exposed.items() if depth == upper), None)
    witness = None
    if worst:
        record = events[worst]
        witness = dict(drop=[names[i] for i in worst], weights=record['weights'],
                       lost_directions=[[names[a], names[b]] for a, b in record['pairs']])
        assert len(witness['lost_directions']) == upper
    return dict(J=upper, worst_release_count=sum(depth == upper for depth in exposed.values()),
                witness=witness)


def exact_policy(stress, events, names, budget):
    m = len(names)
    greedy = stress.lex_greedy(events, m, budget)
    seed_sets = (stress.lex_greedy(events, m, budget, (i,)) for i in range(m))
    seeded = min(seed_sets, key=lambda anchors: stress.policy_score(events, anchors))
    anchors = min([greedy, seeded], key=lambda a: stress.policy_score(events, a))
    upper = max(stress.policy_score(events, anchors), default=0)
    lower = upper
    certificate = None
    while upper:
        forced, edges = stress.threshold_graph(events, upper - 1)
        proof, searched = stress.cover_proof(edges, budget - len(forced))
        if proof is not None:
            checked = stress.verify_proof(proof, set(edges), budget - len(forced))
            certificate = dict(threshold=upper - 1, forced=forced, edges=edges, tree=proof,
                               nodes_searched=searched, nodes_checked=checked)
            if 'cliques' in proof:
                certificate['anchors_required'] = len(forced) + sum(len(clique) - 1 for clique in proof['cliques'])
            break
        anchors = stress.cover_candidate(events, m, budget, upper - 1)
        if anchors is None:
            raise RuntimeError('No lower certificate or tighter feasible upper certificate was found')
        upper = max(stress.policy_score(events, anchors), default=0)
        lower = upper
    policies = {}
    for tag, policy in [('greedy', greedy), ('best_single_start', seeded), ('certified', anchors)]:
        assert len(set(policy)) == budget
        policies[tag] = dict(anchors=[names[i] for i in policy], **evaluate(stress, events, policy, names))
    assert policies['certified']['J'] == upper
    return dict(budget=budget, lower_bound=lower, upper_bound=upper, policies=policies,
                cover_proof=certificate)


def compare_releases(events_by_roster, rosters, left, right):
    a = rosters[left].index.tolist()
    b = rosters[right].index.tolist()
    common_set = set(a) & set(b)
    common = sorted(common_set)
    depth_a = {tuple(a[i] for i in drop): event['J'] for drop, event in events_by_roster[left].items()}
    depth_b = {tuple(b[i] for i in drop): event['J'] for drop, event in events_by_roster[right].items()}
    rows = {}
    for size in (1, 2):
        joint = [(depth_a.get(drop, 0), depth_b.get(drop, 0)) for drop in combinations(common, size)]
        rows[str(size)] = dict(
            shared=len(joint), increased=sum(y > x for x, y in joint), decreased=sum(y < x for x, y in joint),
            unchanged=sum(y == x for x, y in joint), activated=sum(not x and y > 0 for x, y in joint),
            deactivated=sum(x > 0 and not y for x, y in joint),
            left_only=math.comb(len(a), size) - len(joint), right_only=math.comb(len(b), size) - len(joint),
        )
    return rows


def crosscheck_archive(bundle, names, events, first_budget):
    base = bundle / 'large_joint'
    archive_summary = json.loads((base / 'mmlu_cap2_summary.json').read_text(encoding='utf-8'))
    archive_depth = json.loads((base / 'mmlu_cap2_depth.json').read_text(encoding='utf-8'))
    assert archive_summary['names'] == names
    assert len(events) == len(archive_depth['events'])
    for archived in archive_depth['events']:
        record = events[tuple(archived['drop'])]
        assert record['I'] == archived['I'] and record['J'] == archived['J']
        assert record['weights'] == archived['weights']
        assert record['pairs'] == [tuple(pair) for pair in archived['pairs']]
    cap_policy = archive_summary['policies'][1]
    assert cap_policy['budget'] == first_budget['budget']
    assert cap_policy['lb'] == cap_policy['ub'] == first_budget['upper_bound']
    return cap_policy['anchors']


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=root)
    parser.add_argument('--input', type=Path, default=root / 'inputs/bb/mmlu.tsv')
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--compiler', default='g++')
    args = parser.parse_args()
    out = args.out.resolve()
    local = out / 'solver'
    local.mkdir(parents=True, exist_ok=True)
    for directory, variable in [('tmp', 'TMPDIR'), ('cache', 'XDG_CACHE_HOME')]:
        (out / directory).mkdir(exist_ok=True)
        os.environ[variable] = str(out / directory)
    sys.dont_write_bytecode = True
    for source, filename in [('large_joint/stress.py', 'stress.py'), ('large_joint/depth.cpp', 'depth.cpp'),
                             ('src/core.py', 'core.py')]:
        shutil.copyfile(args.bundle / source, local / filename)
    sys.path.insert(0, str(local))
    import stress
    executable = local / 'depth'
    subprocess.run([args.compiler, '-O3', '-std=c++17', str(local / 'depth.cpp'), '-o', str(executable)], check=True)
    tasks, rosters, row_audit = read_rows(args.input)
    results, event_sets = {}, {}
    budget = len(rosters['first']) // 2
    for tag, roster in rosters.items():
        names = roster.index.tolist()
        folds, n, counts = counts_for_roster(roster, tasks)
        if tag == 'first':
            reference_names, reference_tasks, _, reference_n, reference_counts = stress.load(args.input, 4)
            assert names == reference_names and tasks == reference_tasks and n == reference_n
            assert np.array_equal(counts, reference_counts)
        eligible, vulnerable, active = stress.candidate_index(counts, n)
        check_index(counts, n, eligible, active)
        events = stress.depth_jobs(active, counts, n, folds, executable, args.workers, 2)
        stress.confirm_witnesses(events, folds, n)
        event_sets[tag] = events
        budgets = [budget] if len(names) // 2 == budget else [budget, len(names) // 2]
        results[tag] = dict(
            names=names, roster_size=len(names), fold_sizes=list(map(len, folds)), denominator=n,
            eligible=eligible, vulnerable=vulnerable, active=len(events), active_singletons=sum(len(d) == 1 for d in events),
            releases=len(names) * (len(names) + 1) // 2, independent_index_checked=True,
            witnesses_replayed=len(events), max_I=max(r['I'] for r in events.values()),
            unanchored_J=max(r['J'] for r in events.values()),
            budgets={str(b): exact_policy(stress, events, names, b) for b in budgets},
        )
        write_json(out / f'{tag}_depth.json', dict(names=names, events=[dict(drop=d, **r) for d, r in events.items()]), indent=None)
        print(tag, {str(b): results[tag]['budgets'][str(b)]['upper_bound'] for b in budgets}, flush=True)
    assert results['first']['names'] == results['last']['names']
    names = results['first']['names']
    archived_anchors = crosscheck_archive(args.bundle, names, event_sets['first'], results['first']['budgets'][str(budget)])
    transfer = {}
    for source, target in [('first', 'last'), ('last', 'first')]:
        policies = results[source]['budgets'][str(budget)]['policies']
        transfer[f'{source}_to_{target}'] = {
            tag: evaluate(stress, event_sets[target], [names.index(a) for a in policy['anchors']], names)
            for tag, policy in policies.items()
        }
    transfer['archive_first_policy'] = dict(anchors=[names[i] for i in archived_anchors],
                                           **{tag: evaluate(stress, event_sets[tag], archived_anchors, names)
                                              for tag in ('first', 'last')})
    comparisons = {
        f'{a}_vs_{b}': compare_releases(event_sets, rosters, a, b)
        for a, b in [('first', 'last'), ('first', 'drop_conflicts'), ('last', 'drop_conflicts')]
    }
    write_json(out / 'summary.json', dict(
        row_audit=row_audit, settings=dict(g=4, cap=2, original_lead='1/4', weights='full simplex',
                                         withdrawal_ties='loss', task_ranks='competition', fixed_budget=budget),
        rosters=results, archive_first_all_active_events_match=True, reciprocal_transfer=transfer,
        release_depth_comparisons=comparisons,
    ))
    artifacts = [out / filename for filename in ['summary.json', 'first_depth.json', 'last_depth.json', 'drop_conflicts_depth.json']]
    script = Path(__file__).resolve()
    if script.parent == out:
        artifacts.append(script)
    artifacts.extend(local / filename for filename in ['core.py', 'depth.cpp', 'stress.py'])
    (out / 'SHA256SUMS').write_text(''.join(f'{sha256(path)}  {path.relative_to(out).as_posix()}\n' for path in sorted(artifacts)),
                                   encoding='utf-8')


if __name__ == '__main__':
    main()
