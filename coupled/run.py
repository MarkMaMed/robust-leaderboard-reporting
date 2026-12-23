from collections import defaultdict
from itertools import combinations
from math import comb
from pathlib import Path
import csv
import json

ROOT = Path('coupled')
OBJECTIVES = ('J', 'I', 'U', 'J_separate_exits', 'I_separate_exits')


def load(path):
    return json.loads(Path(path).read_text())


def summarize(rows, objective, objectives=OBJECTIVES):
    minimum = min(row[objective] for row in rows)
    tied = [row for row in rows if row[objective] == minimum]
    alternatives = [key for key in ('U', 'J', 'I') if key != objective and key in tied[0]]
    selected = min(tied, key=lambda row: tuple(row[key] for key in alternatives) + (row['mask'],))
    return {
        'optimum': minimum,
        'n_ties': len(tied),
        'ranges': {
            key: [min(row[key] for row in tied), max(row[key] for row in tied)]
            for key in objectives
        },
        'selected': selected,
    }


def score(anchor, admissible, view_rows, j, i, u):
    common_j = max(admissible, key=j.__getitem__)
    common_i = max(admissible, key=i.__getitem__)
    max_j, max_i, unions = [], [], []
    for group, masks in zip(view_rows, u, strict=True):
        j_index = max(admissible, key=lambda k: group[k]['joint'])
        i_index = max(admissible, key=lambda k: group[k]['individual'])
        max_j.append(group[j_index]['joint'])
        max_i.append(group[i_index]['individual'])
        seen = 0
        for k in admissible:
            seen |= masks[k]
        unions.append(seen.bit_count())
    return {
        'mask': anchor,
        'J': j[common_j], 'I': i[common_i], 'U': sum(unions),
        'J_separate_exits': sum(max_j), 'I_separate_exits': sum(max_i),
        'J_by_view': max_j, 'I_by_view': max_i, 'U_by_view': unions,
        'J_exits': common_j, 'I_exits': common_i,
    }


def analyze(pair, names, by_view, baselines):
    budget = len(names) // 2
    sizes = 1, 2
    tags = tuple(f'{pair}_{n}' for n in (100, 5000))
    masks = list(combinations(range(len(names)), budget))
    def bits(indices):
        return sum(1 << i for i in indices)
    def to_mask(methods):
        return bits(names.index(method) for method in methods)
    def to_names(mask):
        return [name for i, name in enumerate(names) if mask & (1 << i)]
    drops = sorted(bits(drop) for size in sizes for drop in combinations(range(len(names)), size))
    assert len(drops) == len(names) + comb(len(names), 2)
    assert budget < len(names)
    view_rows = []
    view_union_masks = []
    for tag in tags:
        group = {
            to_mask(row['drop'].split('|')): row
            for row in by_view[tag]
        }
        assert sorted(group) == drops and len(group) == len(by_view[tag])
        individual = sorted({tuple(direction) for row in group.values() for direction in row['directions']})
        ordinal = {p: k for k, p in enumerate(individual)}
        for drop, row in group.items():
            assert row['d'] == drop.bit_count()
            assert row['individual'] == len({tuple(direction) for direction in row['directions']})
            assert row['joint'] == len({tuple(direction) for direction in row['broken']})
            assert set(map(tuple, row['broken'])) <= set(map(tuple, row['directions']))
            assert all(not to_mask(direction) & drop for direction in row['directions'])
        view_rows.append(group)
        view_union_masks.append({
            drop: bits(ordinal[tuple(direction)] for direction in row['directions'])
            for drop, row in group.items()
        })
    j = {drop: sum(group[drop]['joint'] for group in view_rows) for drop in drops}
    i = {drop: sum(group[drop]['individual'] for group in view_rows) for drop in drops}
    unanchored = score(0, drops, view_rows, j, i, view_union_masks)
    records = []
    for mask in sorted(map(bits, masks)):
        admissible = [drop for drop in drops if not mask & drop]
        row = score(mask, admissible, view_rows, j, i, view_union_masks)
        assert row['J'] <= row['I'] <= row['U']
        assert row['J'] <= row['J_separate_exits'] <= row['I_separate_exits']
        assert row['I'] <= row['I_separate_exits'] <= row['U']
        records.append(row)
    independent = {'J': [], 'I': [], 'U': []}
    for k, tag in enumerate(tags):
        one_view = [
            {'mask': row['mask'], **{key: row[f'{key}_by_view'][k] for key in independent}}
            for row in records
        ]
        assert unanchored['U_by_view'][k] == int(baselines[tag]['vulnerable_unanchored'])
        assert min(row['U'] for row in one_view) == int(baselines[tag]['eligible']) - int(baselines[tag]['exact'])
        for key in independent:
            independent[key].append(summarize(one_view, key, ('J', 'I', 'U')))
    def label(row):
        result = {**row, 'anchors': to_names(row['mask'])}
        for objective in ('J', 'I'):
            if f'{objective}_exits' not in row:
                continue
            drop = row[f'{objective}_exits']
            result[f'{objective}_witness'] = {
                'exit_names': to_names(drop),
                'rows': {tag: group[drop] for tag, group in zip(tags, view_rows, strict=True)},
                'tie_count': sum(
                    not row['mask'] & d and value == row[objective]
                    for d, value in (j if objective == 'J' else i).items()
                ),
            }
        return result
    summaries = {key: summarize(records, key) for key in OBJECTIVES}
    for summary in summaries.values():
        summary['selected'] = label(summary['selected'])
    for summaries_by_view in independent.values():
        for summary in summaries_by_view:
            summary['selected'] = label(summary['selected'])
    eligible = sum(int(base['eligible']) for base in baselines.values())
    return {
        'tags': tags, 'names': names, 'budget': budget, 'n_anchor_sets': len(masks),
        'eligible_directions': eligible, 'unanchored': label(unanchored),
        'shared': summaries, 'independent': independent,
    }


def flatten(pair, space, result):
    data = {
        'pair': pair, 'space': space, 'budget': result['budget'],
        'eligible': result['eligible_directions'],
    }
    for objective in OBJECTIVES:
        data[f'{objective}_unanchored'] = result['unanchored'][objective]
        data[f'{objective}_shared_min'] = result['shared'][objective]['optimum']
    for objective in ('J', 'I', 'U'):
        data[f'{objective}_independent_min'] = sum(r['optimum'] for r in result['independent'][objective])
        data[f'{objective}_shared_optima'] = result['shared'][objective]['n_ties']
        for other in ('J', 'I', 'U'):
            if objective == other:
                continue
            low, high = result['shared'][objective]['ranges'][other]
            data[f'{other}_when_{objective}_min'] = low
            data[f'{other}_when_{objective}_max'] = high
        data[f'{objective}_first_anchors'] = '|'.join(result['shared'][objective]['selected']['anchors'])
    data['J_unanchored_first_exits'] = '|'.join(result['unanchored']['J_witness']['exit_names'])
    data['J_optimized_first_exits'] = '|'.join(result['shared']['J']['selected']['J_witness']['exit_names'])
    return data


def main():
    indexed = defaultdict(lambda: defaultdict(list))
    for row in load('results/joint.json'):
        assert row['d'] in (1, 2)
        indexed[row['space']][row['tag']].append(row)
    with Path('bounded/views.csv').open(newline='') as handle:
        baseline_rows = {
            (r['space'], r['tag']): r for r in csv.DictReader(handle) if r['cap'] == '2'
        }
    outputs, table, exclusions = {}, [], {}
    for space, by_view in sorted(indexed.items()):
        outputs[space] = {}
        for tag in sorted(by_view):
            if not tag.endswith('_100'):
                continue
            pair = tag.removesuffix('_100')
            partner = f'{pair}_5000'
            names = load(f'results/{tag}.json')['names']
            other = load(f'results/{partner}.json')['names']
            if sorted(names) != sorted(other):
                exclusions[pair] = {
                    'only_100': sorted(set(names) - set(other)),
                    'only_5000': sorted(set(other) - set(names)),
                }
                continue
            assert names == sorted(names)
            baselines = {t: baseline_rows[(space, t)] for t in (tag, partner)}
            result = analyze(pair, names, by_view, baselines)
            outputs[space][pair] = result
            table.append(flatten(pair, space, result))
    assert len(exclusions) == 1 and all(len(group) == 5 for group in outputs.values())
    document = {'threshold': '1/4', 'cap': 2, 'omitted': exclusions, 'results': outputs}
    (ROOT / 'pairs.json').write_text(json.dumps(document, indent=2) + '\n')
    with (ROOT / 'pairs.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, table[0])
        writer.writeheader()
        writer.writerows(table)
    numeric = [key for key, value in table[0].items() if isinstance(value, int) and 'optima' not in key]
    with (ROOT / 'totals.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['space', *numeric])
        for space in sorted(indexed):
            subset = [r for r in table if r['space'] == space]
            writer.writerow([space, *(sum(r[key] for r in subset) for key in numeric)])


if __name__ == '__main__':
    main()

