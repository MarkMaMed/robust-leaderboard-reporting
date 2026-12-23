"""Certified reporting-list bounds for at most k simultaneous shared-release losses."""
import argparse
import base64
from collections import Counter
import csv
from gzip import GzipFile, open as gzip_open
from itertools import combinations
import json
from pathlib import Path
from random import Random
import subprocess
import sys

import numpy as np


def read_json(path):
    with gzip_open(path, "rt", encoding="utf-8") as source:
        return json.load(source)


def write_json(path, value):
    with path.open("wb") as sink, GzipFile(filename="", fileobj=sink, mode="wb", mtime=0) as out:
        out.write(json.dumps(value, separators=(",", ":")).encode())


def bit_ids(bits):
    while bits:
        low = bits & -bits
        yield low.bit_length() - 1
        bits ^= low


def bits_of(items):
    return sum(1 << int(i) for i in items)


def greedy_independent(available, neighbors, rng):
    result = []
    while available:
        scores = [(int((neighbors[i] & available).bit_count()), i) for i in bit_ids(available)]
        best_degree = min(scores)[0]
        node = rng.choice([i for degree, i in scores if degree == best_degree])
        result.append(node)
        available &= ~(neighbors[node] | (1 << node))
    return sorted(result)


def optimized_independent(available, neighbors, solver):
    ids = list(bit_ids(available))
    edges = [(i, j) for i, j in combinations(range(len(ids)), 2)
             if (1 << ids[j]) & neighbors[ids[i]]]
    problem = f"{len(ids)} {len(edges)} 5000\n" + "".join(f"{i} {j}\n" for i, j in edges)
    result = subprocess.run([str(solver)], input=problem, text=True, check=True, capture_output=True)
    numbers = result.stdout.split()
    picked = sorted(ids[int(i)] for i in numbers[4:])
    assert int(numbers[0]) == len(picked)
    return picked


def lower_classes(result, solver):
    count = result["eligible"]
    neighbors = [0] * count
    for a, b, *_ in result["witnesses"]:
        neighbors[a] |= 1 << b
        neighbors[b] |= 1 << a
    first = sorted(result["chosen"])
    left = ((1 << count) - 1) ^ bits_of(first)
    random = Random(30479)
    best_two, best_three = [first, []], [first, [], []]
    second_options = [greedy_independent(left, neighbors, random) for _ in range(150)]
    if solver is not None:
        second_options.append(optimized_independent(left, neighbors, solver))
    for second in second_options:
        rest = left ^ bits_of(second)
        if len(second) > len(best_two[1]):
            best_two = [first, second]
        third = max((greedy_independent(rest, neighbors, random) for _ in range(4)), key=len)
        if len(second) + len(third) > len(best_three[1]) + len(best_three[2]):
            best_three = [first, second, third]
    if solver is not None:
        for second in (best_two[1], best_three[1]):
            third = optimized_independent(left ^ bits_of(second), neighbors, solver)
            if len(second) + len(third) > len(best_three[1]) + len(best_three[2]):
                best_three = [first, second, third]
    for classes in ([first], best_two, best_three):
        full = set()
        for group in classes:
            assert not full.intersection(group)
            assert all(not (neighbors[i] & bits_of(group)) for i in group)
            full.update(group)
    return [first], best_two, best_three


def threshold_for_edge(ranks, endpoints, sums, variant):
    """Recover one legal shared cut per cell from integral pair-frontier sums."""
    cells = ranks[:, :, endpoints]
    # Each of four endpoints can itself be the entrant's tied score.
    beats = cells[..., None] < cells[:, :, None, :]
    x = beats[..., 1].astype(np.int8) - beats[..., 0]
    y = beats[..., 3].astype(np.int8) - beats[..., 2]
    low_x = x.min(axis=2)
    low_y = np.where(x == low_x[:, :, None], y, 2).min(axis=2)
    min_y = y.min(axis=2)
    split = low_y != min_y
    step = np.asarray(sums)[:, 0] - low_x.sum(axis=0)
    assert np.all((step >= 0) & (step <= split.sum(axis=0)))
    assert np.array_equal(np.asarray(sums)[:, 1], low_y.sum(axis=0) - step)
    order = split if variant == 0 else split[::-1]
    switch_order = np.cumsum(order, axis=0)
    switch_order = switch_order if variant == 0 else switch_order[::-1]
    use_other = split & (switch_order <= step)
    match = (x == (low_x + use_other)[:, :, None]) & (y == (low_y - use_other)[:, :, None])
    if variant == 0:
        thresholds = np.where(match, cells, np.iinfo(cells.dtype).max).min(axis=2)
    else:
        thresholds = np.where(match, cells, 0).max(axis=2)
    assert np.all(match.any(axis=2))
    return thresholds


def weight_dot(coefficients, weights, ranks_bound):
    array_type = np.int64 if sum(weights) * ranks_bound <= np.iinfo(np.int64).max else object
    return coefficients @ np.asarray(weights, dtype=array_type)


def losing_ids(qualification, gaps, pairs, model, refs, entry_changes):
    drop, w = refs
    n, _, m = model[6:9]
    assert sum(w) > 0 and min(w) >= 0 and -1 <= drop < m
    a, b = pairs.T
    bound = 4 * n * (m + 1)
    new = gaps[drop + 1] + (entry_changes[:, b] - entry_changes[:, a]).T
    old_positive = weight_dot(qualification, w, bound) >= 0
    new_nonpositive = weight_dot(new, w, bound) <= 0
    return tuple(map(int, np.flatnonzero(old_positive & new_nonpositive & (a != drop) & (b != drop))))


def group_candidates(ranks, pairs, model, witnesses, variants):
    gaps, _, qualifier = model[:3]
    by_group = {}

    def add_group(drop, w, effects, description, required=()):
        group = losing_ids(qualifier, gaps, pairs, model, (drop, w), effects)
        assert set(required) <= set(group)
        if len(group) >= 3:
            by_group.setdefault(group, description)

    m = ranks.shape[2]
    for i, (p, q, drop, w, sums) in enumerate(witnesses):
        if sums is None:
            add_group(drop, w, 0 * gaps[0, :m, :].T, ("edge", i, 0), (p, q))
            continue
        endpoints = [*pairs[p], *pairs[q]]
        for v in range(variants):
            thresholds = threshold_for_edge(ranks, endpoints, sums, v)
            effects = (thresholds[:, :, None] < ranks).sum(axis=0)
            add_group(drop, w, effects, ("edge", i, v), (p, q))

    n, g, _ = ranks.shape
    weight_vectors = [tuple(int(i == j) for i in range(g)) for j in range(g)] + [(1,) * g]
    for template in range(m):
        effects = (ranks[:, :, template, None] < ranks).sum(axis=0)
        for drop in range(-1, m):
            for w in weight_vectors:
                add_group(drop, w, effects, ("template", drop, w, template))
    return by_group


def weighted_cover(group_dict, size, k):
    """Propose a fractional cover and verify a rounded integer certificate."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    groups = [row for row in group_dict if len(row) > k]
    groups.sort(key=lambda row: (-len(row), row))
    rows = [i for group in groups for i in group] + list(range(size))
    cols = [i for i, group in enumerate(groups) for _ in group] + list(range(len(groups), len(groups) + size))
    constraint = coo_matrix((-np.ones(len(rows)), (rows, cols)), shape=(size, len(groups) + size)).tocsc()
    costs = np.asarray([k] * len(groups) + [1] * size)
    proposal = linprog(costs, A_ub=constraint, b_ub=-np.ones(size), bounds=(0, None), method="highs")
    assert proposal.success and np.isfinite(proposal.x).all()
    den = 1 << 30
    counts = [0] * size
    group_cover = []
    for group, value in zip(groups, proposal.x):
        numerator = max(0, int(round(float(value) * den)))
        if numerator:
            for i in group:
                counts[i] += numerator
            group_cover.append((group, numerator))
    singles = [max(0, den - c) for c in counts]
    assert all(a + b >= den for a, b in zip(counts, singles))
    objective = k * sum(c for _, c in group_cover) + sum(singles)
    return den, group_cover, singles, objective


def design_witness(ranks, pairs, witnesses, reference):
    if reference[0] == "edge":
        _, edge_index, v = reference
        p, q, drop, w, sums = witnesses[edge_index]
        if sums is None:
            return drop, w, None
        endpoint_order = [*pairs[p], *pairs[q]]
        threshold = threshold_for_edge(ranks, endpoint_order, sums, v)
    else:
        _, drop, w, template = reference
        threshold = ranks[:, :, template]
    assert threshold.min() >= 0 and threshold.max() <= 255
    code = base64.b64encode(np.asarray(threshold, dtype=np.uint8).tobytes()).decode("ascii")
    return drop, w, code


def generate_view(ranks, names, record, base_check, variants, solver):
    pairs, model = base_check.view_model(ranks, names, "simplex")
    assert (record["names"], record["pairs"], record["space"]) == (names, pairs, "simplex")
    result = record["results"]["both"]
    classes = lower_classes(result, solver)
    pairs_np = np.asarray(pairs)
    support = group_candidates(ranks, pairs_np, model, result["witnesses"], variants)
    upper = {}
    chosen_groups = {}
    for k in (2, 3):
        den, cover, singles, numerator = weighted_cover(support, len(pairs), k)
        used = []
        for group, quantity in cover:
            if group not in chosen_groups:
                entry = design_witness(ranks, pairs_np, result["witnesses"], support[group])
                chosen_groups[group] = (len(chosen_groups), [group, *entry])
            used.append((chosen_groups[group][0], quantity))
        upper[str(k)] = dict(denominator=den, groups=used, singleton_numerators=singles,
                             objective_numerator=numerator, integer_bound=numerator // den)
    info = dict(tag=record["tag"], names=names, directions=pairs, candidate_groups=len(support),
                archived_pair_witnesses=len(result["witnesses"]),
                groups=[row for _, row in chosen_groups.values()])
    info["upper"] = upper
    info["partitions"] = classes
    return info, pairs, model


def sorted_competition(ranks):
    order = np.argsort(ranks, axis=2, kind="stable")
    values = np.take_along_axis(ranks, order, axis=2)
    starts = np.concatenate((np.ones((*values.shape[:2], 1), dtype=bool),
                             values[:, :, 1:] != values[:, :, :-1]), axis=2)
    placed = np.maximum.accumulate(starts * np.arange(ranks.shape[2]), axis=2)
    return np.take_along_axis(placed, np.argsort(order, axis=2), axis=2).sum(axis=0)


def verify_exposure(ranks, before, pairs, record):
    group, drop, w, encoded = record
    n, g, m = ranks.shape
    assert type(drop) is int and -1 <= drop < m
    assert len(w) == g and sum(w) > 0 and all(type(v) is int and v >= 0 for v in w)
    assert list(group) == sorted(set(group)) and all(0 <= i < len(pairs) for i in group)
    kept = [i for i in range(m) if i != drop]
    panel = ranks[:, :, kept]
    if encoded is None:
        after = sorted_competition(panel)
    else:
        raw = base64.b64decode(encoded, validate=True)
        assert len(raw) == n * g
        threshold = np.frombuffer(raw, dtype=np.uint8).reshape(n, g, 1)
        # A threshold is a concrete placement even when it ties a withdrawn score.
        after = sorted_competition(np.concatenate((panel, threshold), axis=2))[:, :-1]
    for i in group:
        a, b = pairs[i]
        assert a in kept and b in kept
        old_gap = sum(v * int(x) for v, x in zip(w, before[:, b] - before[:, a]))
        new_gap = sum(v * int(x) for v, x in zip(w, after[:, kept.index(b)] - after[:, kept.index(a)]))
        assert 4 * old_gap >= n * sum(w) and new_gap <= 0


def verify_view(info, one_cert, ranks, names, pairs, model, base_check):
    assert (info["tag"], info["names"], info["directions"]) == (one_cert["tag"], names, pairs)
    one = next(item for item in one_cert["lists"]
               if item["policy"] == "both" and item["mode"] == "shared")
    assert info["partitions"][0] == [one["selected"]]
    trace_edges = [base_check.check_edge(one_cert["witnesses"][i], pairs, model,
                                        "simplex", "both", "shared") for i in one["edges"]]
    base_check.check_upper(len(pairs), trace_edges, len(one["selected"]) + 1, one["upper"])
    class_proofs = {tuple(row["directions"]): row["exclusions"] for row in info["class_proofs"]}
    assert len(class_proofs) == len(info["class_proofs"])
    lower_check = Counter()
    verified_classes = {tuple(one["selected"])}
    lower_check.update(base_check.check_lower(one["selected"], one["exclude"], pairs, model,
                                              "simplex", "both", "shared"))
    for k, classes in enumerate(info["partitions"], 1):
        assert len(classes) == k
        used = set()
        for group in classes:
            assert group == sorted(set(group)) and all(0 <= i < len(pairs) for i in group)
            assert not used.intersection(group)
            used.update(group)
            if tuple(group) in verified_classes:
                continue
            lower_check.update(base_check.check_lower(group, class_proofs.pop(tuple(group)),
                                                      pairs, model, "simplex", "both", "shared"))
            verified_classes.add(tuple(group))
    assert not class_proofs
    before = sorted_competition(ranks)
    for exposure in info["groups"]:
        verify_exposure(ranks, before, pairs, exposure)

    upper_values = [len(one["selected"])]
    for k in (2, 3):
        cover = info["upper"][str(k)]
        den, singles, pieces = cover["denominator"], cover["singleton_numerators"], cover["groups"]
        assert type(den) is int and den > 0
        assert len(singles) == len(pairs) and all(type(x) is int and x >= 0 for x in singles)
        tally = singles.copy()
        cost = sum(singles)
        for group_idx, numerator in pieces:
            assert 0 <= group_idx < len(info["groups"]) and type(numerator) is int and numerator > 0
            for i in info["groups"][group_idx][0]:
                tally[i] += numerator
            cost += k * numerator
        assert min(tally) >= den and cost == cover["objective_numerator"]
        assert cost // den == cover["integer_bound"]
        upper_values.append(cost // den)

    row = dict(view=info["tag"], eligible=len(pairs), witnessed_groups=info["candidate_groups"],
               pair_witnesses=info["archived_pair_witnesses"], groups_checked=len(info["groups"]),
               selected_pairs_certified=lower_check["selected_pairs"],
               release_contexts_certified=lower_check["contexts"])
    for k, (parts, upper) in enumerate(zip(info["partitions"], upper_values), 1):
        lower = sum(map(len, parts))
        assert lower <= upper
        row[f"lower_{k}"] = lower
        row[f"upper_{k}"] = upper
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--solver", type=Path)
    parser.add_argument("--tags", nargs="+")
    parser.add_argument("--variants", choices=(1, 2), type=int, default=2)
    parser.add_argument("--verify", action="store_true", help="Check saved certificates without optimizing")
    config = parser.parse_args()
    sys.path.insert(0, str(config.bundle.resolve() / "entrant_certificate"))
    import check as base_check

    if not config.verify:
        from build import integer_proposal
        config.output.mkdir(parents=True, exist_ok=False)
    tags = config.tags or base_check.TAGS
    rows = []
    for tag in tags:
        family, size = tag.rsplit("_", 1)
        ranks, names, _ = base_check.raw_ranks(config.inputs / f"{family}_performance_top{size}.csv", tag)
        one_cert = read_json(config.bundle / "entrant_certificate" / "certificates" / f"{tag}.simplex.json.gz")
        out_file = config.output / f"{tag}.json.gz"
        if config.verify:
            info = read_json(out_file)
            pairs, model = base_check.view_model(ranks, names, "simplex")
        else:
            archived = read_json(config.bundle / "entrant" / f"{tag}.simplex.json.gz")
            info, pairs, model = generate_view(ranks, names, archived, base_check, config.variants, config.solver)
            base = tuple(info["partitions"][0][0])
            groups = dict.fromkeys(tuple(group) for partition in info["partitions"] for group in partition)
            groups.pop(base)
            info["class_proofs"] = []
            for group in groups:
                exclusions = [[*context, *integer_proposal(forms)]
                              for context, forms in base_check.nonedge_contexts(group, pairs, model,
                                                                              "simplex", "both", "shared")
                              if forms is not None]
                info["class_proofs"].append(dict(directions=group, exclusions=exclusions))
            # The independent checker always receives the serialized certificate.
            write_json(out_file, info)
            info = read_json(out_file)
        row = verify_view(info, one_cert, ranks, names, pairs, model, base_check)
        rows.append(row)
        print(row, flush=True)
    rows.append(dict(view="total", **{key: sum(row[key] for row in rows) for key in rows[0]
                                      if key != "view"}))
    print(rows[-1], flush=True)
    if not config.verify:
        with (config.output / "bounds.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with (config.output / "bounds.csv").open(encoding="utf-8", newline="") as src:
            expected = {row["view"]: row for row in csv.DictReader(src)}
        for row in rows:
            if row["view"] != "total" or config.tags is None:
                assert expected[row["view"]] == {key: str(value) for key, value in row.items()}


if __name__ == "__main__":
    main()

