from collections import defaultdict
from functools import lru_cache
from itertools import permutations
from pathlib import Path
import json
from fractions import Fraction
import numpy as np
from core import domain
from data import wei

ROOT = Path('coupled')


def min_anchors(threats):
    forced = set().union(*(drop for drop in threats if len(drop) == 1))
    edges = frozenset(tuple(sorted(drop)) for drop in threats if not drop & forced)
    assert all(len(edge) == 2 for edge in edges)

    @lru_cache(maxsize=None)
    def vertex_cover(remaining):
        if not remaining:
            return frozenset()
        a, b = min(remaining)
        covers = [
            vertex_cover(frozenset(e for e in remaining if vertex not in e)) | {vertex}
            for vertex in (a, b)
        ]
        return min(covers, key=lambda c: (len(c), sorted(c)))

    return forced | vertex_cover(edges)


def rerank(r, live):
    ranks = r[:, :, live]
    return (ranks[:, :, :, None] > ranks[:, :, None, :]).sum((0, 3))


def verify_rows(all_views, space, tag, rows):
    ranking, names, criteria = all_views[tag]
    n, g, m = ranking.shape
    W = domain(g, space)
    full = rerank(ranking, list(range(m)))
    original = W @ full
    f_full = 4 * (original[:, None, :] - original[:, :, None]) - n * W.sum(1)[:, None, None]
    verifications = {}
    for row in rows:
        drop = frozenset(row['drop'].split('|'))
        live = [i for i, name in enumerate(names) if name not in drop]
        kept = rerank(ranking, live)
        weighted = W @ kept
        f = f_full[:, live][:, :, live]
        h = weighted[:, :, None] - weighted[:, None, :]
        individually = np.any((f >= 0) & (h >= 0), axis=0)
        for a, b in permutations(range(g), 2):
            individually |= (f[a] > 0) & (f[b] < 0) & (f[a] * h[b] - f[b] * h[a] >= 0)
        actual_individual = {
            (names[live[a]], names[live[b]]) for a, b in permutations(range(len(live)), 2)
            if individually[a, b]
        }
        assert actual_individual == set(map(tuple, row['directions']))
        weights = np.array(row['weights'], dtype=np.int64)
        total_weight = weights.sum()
        assert (weights >= 0).all() and total_weight > 0
        if space == 'near':
            assert (4 * g * weights >= 3 * total_weight).all()
        before, after = weights @ full[:, live], weights @ kept
        exact_denominator = int(n * total_weight)
        actual_joint = {
            (names[live[a]], names[live[b]]): {
                'before': str(Fraction(int(before[b] - before[a]), exact_denominator)),
                'after': str(Fraction(int(after[b] - after[a]), exact_denominator)),
            }
            for a, b in permutations(range(len(live)), 2)
            if 4 * (before[b] - before[a]) >= exact_denominator and after[b] <= after[a]
        }
        assert set(actual_joint) == set(map(tuple, row['broken']))
        verifications[drop] = {
            'metrics': criteria,
            'weights': row['weights'],
            'joint_ls': [
                {'direction': list(pair), **leads} for pair, leads in actual_joint.items()
            ],
        }
    return verifications


def main():
    coupled = json.loads((ROOT / 'pairs.json').read_text())['results']
    archive = json.loads(Path('results/joint.json').read_text())
    all_views = {tag: (ranking, names, criteria) for tag, ranking, names, criteria, *_ in wei()}
    results = []
    verified = 0
    for space, settings in coupled.items():
        for pair, summary in settings.items():
            by_drop = defaultdict(list)
            raw_checks = {}
            for tag in summary['tags']:
                relevant = [row for row in archive if row['tag'] == tag and row['space'] == space]
                raw_checks[tag] = verify_rows(all_views, space, tag, relevant)
                verified += len(relevant)
                for row in relevant:
                    drop = frozenset(row['drop'].split('|'))
                    by_drop[drop].append(row)
            assert all(len(rows) == 2 for rows in by_drop.values())
            checks = {}
            for objective, field in [('J', 'joint'), ('I', 'individual')]:
                optimum = summary['shared'][objective]['optimum']
                critical = {
                    threshold: [drop for drop, rows in by_drop.items() if sum(r[field] for r in rows) > threshold]
                    for threshold in (optimum - 1, optimum)
                }
                cover = {threshold: min_anchors(drops) for threshold, drops in critical.items()}
                assert len(cover[optimum]) <= summary['budget'] < len(cover[optimum - 1])
                checks[objective] = {
                    threshold: {'min_anchors': len(anchors), 'one_minimum_set': sorted(anchors),
                                'threats': len(critical[threshold])}
                    for threshold, anchors in cover.items()
                }
            witnesses = {}
            for objective in ('J', 'I', 'U'):
                release = summary['shared'][objective]['selected']['J_witness']
                exit_names = frozenset(release['exit_names'])
                witnesses[objective] = {
                    'exit_names': sorted(exit_names),
                    'views': {tag: raw_checks[tag][exit_names] for tag in summary['tags']},
                }
            results.append(dict(space=space, pair=pair, checks=checks, witnesses=witnesses))
    (ROOT / 'verified.json').write_text(json.dumps({'verified_rows': verified, 'results': results}, indent=2) + '\n')
    print('Verified single-view scenarios:', verified)
    for result in results:
        print(result['space'], result['pair'], {
            objective: [f'{threshold}: {details["min_anchors"]}' for threshold, details in levels.items()]
            for objective, levels in result['checks'].items()
        })


if __name__ == '__main__':
    main()

