import csv
import itertools as it
import json
from pathlib import Path

import numpy as np

ROOT = Path("verify")
CAPS = ("1", "2", "3", "all")
SPACES = ("near", "simplex")


def read_csv(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with open(ROOT / path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pair_data(counts, n, space):
    g, m, _ = counts.shape
    basis = np.eye(g, dtype=np.int64)
    if space == "near":
        basis = g * basis + 3
    a, b = np.where(~np.eye(m, dtype=bool))
    diffs = np.einsum("ij,jkl->ikl", basis, counts[:, b] - counts[:, a])
    margin = 4 * diffs.sum(axis=2) - n * basis.sum(axis=1)[:, None]
    eligible = np.any(margin >= 0, axis=0)
    return a[eligible], b[eligible], diffs[:, eligible], margin[:, eligible]


def top_damage(diffs, margin, a, b, included):
    """Forward clipping at threshold and worst harm by sorted contributions."""
    good = np.ones((4, len(included), len(a)), dtype=bool)
    for i, (first, second) in enumerate(zip(a, b)):
        z = diffs[:, i]
        f = margin[:, i]
        rows = list(z[f >= 0])
        rows.extend(f[hi] * z[lo] - f[lo] * z[hi]
                    for hi in np.flatnonzero(f > 0)
                    for lo in np.flatnonzero(f < 0))
        for row in rows:
            damage = np.clip(row, 0, None)
            damage[[first, second]] = 0
            threshold = row.sum()
            if damage.sum() < threshold:
                continue
            ranked = np.argsort(-damage)
            available = ~included[:, ranked]
            selected = available.cumsum(axis=1)
            weighted = available * damage[ranked]
            for j, cap in enumerate((1, 2, 3)):
                good[j, :, i] &= (weighted * (selected <= cap)).sum(axis=1) < threshold
            good[3, :, i] &= weighted.sum(axis=1) < threshold
    return good


def any_failure_reverse(diffs, margin, a, b, included):
    """Reverse clipping on each retained roster before choosing any anchors."""
    g, pair_count, m = diffs.shape
    retained = included.astype(np.int64) @ diffs.reshape(-1, m).T
    retained = retained.reshape(-1, g, pair_count)
    failure = ((retained <= 0) & (margin >= 0)).any(axis=1)
    for i, j in it.combinations(range(g), 2):
        lo, hi = retained[:, i], retained[:, j]
        cross = hi * margin[i] - lo * margin[j]
        failure |= (lo < 0) & (hi > 0) & (cross >= 0)
        failure |= (lo > 0) & (hi < 0) & (cross <= 0)
    failure &= included[:, a] & included[:, b]
    return failure[::-1].copy()


def all_anchor_certificates(failure, sizes, m):
    """OR over subsets of the non-anchor mask at each withdrawal cap."""
    good = []
    for cap in (1, 2, 3, m):
        exists = (sizes[:, None] <= cap) & failure
        for j in range(m):
            fold = exists.reshape(-1, 2, 1 << j, exists.shape[1])
            fold[:, 1] |= fold[:, 0]
        good.append(~exists[::-1])
    return np.asarray(good)


def graph_test(failure, full, bits, ids):
    singles = failure[bits].any(axis=1)
    baseline = bits[singles].sum()
    legal = (ids & baseline) == baseline
    assert np.array_equal(legal, full[0])
    edges = []
    for val1, val2 in it.combinations(bits[~singles], 2):
        edge = val1 | val2
        if failure[edge].any():
            legal &= (ids & edge) != 0
            edges.append(int(edge))
    assert np.array_equal(legal, full[1])
    return singles, edges


def value_at_half(good, half, a, b, bits, cap):
    endpoints = bits[a] | bits[b]
    if cap == "all":
        return (good[half] & ((half[:, None] & endpoints) == endpoints)).sum(axis=1)
    masks = np.array([sum(combo) for combo in it.combinations(bits, int(cap))])
    survive = (masks[:, None] & endpoints) == 0
    present = good[half].astype(np.float32) @ survive.T.astype(np.float32)
    present[(half[:, None] & masks) != 0] = good.shape[1] + 1
    return present.min(axis=1).astype(int)


def evaluate(tag, bundle, space):
    c = np.load(Path("results") / (tag + ".npz"))["C"]
    names = np.asarray(bundle["names"])
    m = len(names)
    ids = np.arange(1 << m)
    bits = 1 << np.arange(m)
    included = (ids[:, None] & bits) != 0
    sizes = included.sum(axis=1)
    budget = m // 2
    half = ids[sizes == budget]
    a, b, diffs, margin = pair_data(c, bundle["summary"]["n"], space)
    forward = top_damage(diffs, margin, a, b, included)
    reverse = any_failure_reverse(diffs, margin, a, b, included)
    independently = all_anchor_certificates(reverse, sizes, m)
    assert np.array_equal(forward, independently), (tag, space)
    counts = forward.sum(axis=2)
    full = counts == len(a)
    graph_forced, edges = graph_test(reverse, full, bits, ids)
    top = bits[np.argsort(c.sum(axis=(0, 2)), kind="stable")[:budget]].sum()
    policies = []
    rows = []
    for score in counts:
        greed = 0
        for _ in range(budget):
            options = greed | bits[(greed & bits) == 0]
            greed = options[np.argmax(score[options])]
        policies.append((half[np.argmax(score[half])], greed, top))
    for j, cap in enumerate(CAPS):
        score = counts[j]
        best, greed, top_policy = policies[j]
        present = value_at_half(forward[j], half, a, b, bits, cap)
        forced = included[full[j]].all(axis=0)
        assert np.array_equal(forced, graph_forced)
        delta = score - counts[-1]
        row = dict(tag=tag, space=space, cap=cap, m=m, budget=budget, eligible=len(a),
                   vulnerable_unanchored=len(a) - score[0], full_minimum=sizes[full[j]].min(),
                   forced=forced.sum(), forced_models="|".join(names[forced]),
                   optimum_count=(score[half] == score[best]).sum(), half_subsets=len(half),
                   full_at_half=int(score[best] == len(a)), random=score[half].mean(),
                   random_num=score[half].sum(), random_applicable=present.mean(),
                   random_applicable_num=present.sum(), random_clawback=delta[half].mean(),
                   random_clawback_num=delta[half].sum())
        for li, (label, mask) in enumerate(zip(("exact", "greedy", "top"), (best, greed, top_policy))):
            row[label] = score[mask]
            row[label + "_applicable"] = present[half.searchsorted(mask)]
            row[label + "_clawback"] = delta[mask]
            row[label + "_under_all"] = counts[-1, mask]
            row[label + "_all_policy_under_cap"] = score[policies[-1][li]]
            row[label + "_anchors"] = "|".join(names[included[mask]])
        rows.append(row)
    comparison = dict(tag=tag, space=space, anchor_masks=len(ids), graph_edges=len(edges),
                      graph_forced=int(graph_forced.sum()))
    for j, label in enumerate(("cap1", "cap2", "cap3", "all")):
        comparison[label + "_full"] = full[j].sum()
        comparison[label + "_full_additional"] = np.count_nonzero(full[j] & ~full[-1])
        comparison[label + "_coverage_mask_difference"] = np.count_nonzero(counts[j] != counts[-1])
        comparison[label + "_half_coverage_mask_difference"] = np.count_nonzero(counts[j, half] != counts[-1, half])
        min_mask = full[j] & (sizes == sizes[full[j]].min())
        comparison[label + "_min_solutions"] = min_mask.sum()
        comparison[label + "_min_additional"] = (min_mask & ~full[-1]).sum()
        comparison[label + "_half_tied_exact_intersection"] = np.count_nonzero(
            (counts[j, half] == counts[j, half].max()) & (counts[-1, half] == counts[-1, half].max()))
        comparison[label + "_policy_matches"] = "|".join(str(int(v == w)) for v, w in zip(policies[j], policies[-1]))
    difference = ids[full[1] & ~full[-1]]
    if len(difference):
        mask = min(difference, key=lambda x: (sizes[x], x))
        pair = np.flatnonzero(~forward[-1, mask])[0]
        examples = ids[(ids & mask) == 0]
        witnesses = examples[reverse[examples, pair]]
        drop = min(witnesses, key=lambda x: (sizes[x], x))
        comparison["example_anchors"] = "|".join(names[included[mask]])
        comparison["example_failed_pair"] = f"{names[a[pair]]} > {names[b[pair]]}"
        comparison["example_unlimited_drop"] = "|".join(names[included[drop]])
    else:
        comparison.update(example_anchors="", example_failed_pair="", example_unlimited_drop="")
    comparison["pair_mask_cap_comparisons"] = int(forward.size)
    return rows, comparison


def main():
    archived = read_csv("bounded/views.csv")
    lookup = {(r["tag"], r["space"], r["cap"]): r for r in archived}
    results = []
    comparisons = []
    for tag in dict.fromkeys(r["tag"] for r in archived):
        bundle = json.loads((Path("results") / (tag + ".json")).read_text())
        for space in SPACES:
            rows, compare = evaluate(tag, bundle, space)
            for row in rows:
                reference = lookup[tag, space, row["cap"]]
                assert set(row) == set(reference)
                for key, value in row.items():
                    if isinstance(value, float):
                        assert abs(value - float(reference[key])) < 1e-10, (key, value, reference[key])
                    else:
                        assert str(value) == reference[key], (tag, space, key, value, reference[key])
            results.extend(rows)
            comparisons.append(compare)
            print(tag, space, "edges", compare["graph_edges"], "two extra",
                  compare["cap2_full_additional"], "three extra", compare["cap3_full_additional"],
                  "two conditional difference", compare["cap2_coverage_mask_difference"], flush=True)
    write_csv("views.csv", results)
    write_csv("comparison.csv", comparisons)
    print("Checked", sum(r["pair_mask_cap_comparisons"] for r in comparisons),
          "pair-mask-cap flags with two algorithms and all 96 archived rows")


if __name__ == "__main__":
    main()

