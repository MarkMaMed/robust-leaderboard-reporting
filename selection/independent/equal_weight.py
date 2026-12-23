"""Exact exploratory check of equal-weight tie-breaking in withheld rosters."""
import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
import random

import numpy as np

POLICIES = ("fixed", "exception")


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def mask_of(indices):
    return sum(1 << int(index) for index in indices)


def exact_solver(n, edges, weights):
    adjacent = [0] * n
    for i, j in edges:
        adjacent[i] |= 1 << j
        adjacent[j] |= 1 << i

    @lru_cache(maxsize=150000)
    def solve(active):
        if not active:
            return 0, 1
        isolated = 0
        minimum_degree = n + 1
        for bit in bits(active):
            neighbours = adjacent[bit.bit_length() - 1] & active
            degree = neighbours.bit_count()
            if degree == 0:
                isolated |= bit
            elif degree < minimum_degree:
                minimum_degree = degree
                pivot = bit
                closed = neighbours | bit
        if isolated:
            value, count = solve(active ^ isolated)
            return value + sum(weights[b.bit_length() - 1] for b in bits(isolated)), count
        component = pending = pivot
        while pending:
            bit = pending & -pending
            new = adjacent[bit.bit_length() - 1] & active & ~component
            component |= new
            pending = (pending ^ bit) | new
        if component != active:
            left, left_count = solve(component)
            right, right_count = solve(active ^ component)
            return left + right, left_count * right_count

        # Positive weights make each optimum maximal. Partition by the first
        # chosen vertex in the closed neighbourhood of the pivot.
        maximum = count = 0
        for bit in bits(closed):
            active ^= bit
            index = bit.bit_length() - 1
            value, ways = solve(active & ~adjacent[index])
            value += weights[index]
            if value > maximum:
                maximum, count = value, ways
            elif value == maximum:
                count += ways
        return maximum, count

    return solve


def solve_lengths(n, edges):
    solve = exact_solver(n, edges, [1] * n)
    answer = solve((1 << n) - 1)
    solve.cache_clear()
    return answer


def solve_secondary(n, edges, qualified, vulnerable):
    base = n + 1
    weights = [base + int(bool(qualified >> i & 1)) for i in range(n)]
    solve = exact_solver(n, edges, weights)
    universe = (1 << n) - 1
    raw, raw_count = solve(universe)
    undiminished, undiminished_count = solve(universe & ~vulnerable)
    solve.cache_clear()
    length, raw_qualified = divmod(raw, base)
    if undiminished == raw:
        return length, raw_qualified, undiminished_count
    # Every raw optimum now contains a vertex triggering the one-unit loss.
    # A list without such a vertex may tie it after the loss is deducted.
    count = raw_count
    if undiminished == raw - 1:
        count += undiminished_count
    return length, raw_qualified - 1, count


def compare(n, train, actual, qualified, vulnerable):
    combined = train | actual
    length, count = solve_lengths(n, train)
    best = solve_secondary(n, train, qualified, vulnerable)
    assert best[0] == length and 1 <= best[2] <= count
    if combined == train:
        return length, count, 0, best[1], best[2], 0
    safe_length, safe_count = solve_lengths(n, combined)
    safe_best = solve_secondary(n, combined, qualified, vulnerable)
    assert safe_length <= length and safe_best[:2] <= best[:2]
    safe = safe_count if safe_length == length else 0
    safe_secondary = safe_best[2] if safe_best[:2] == best[:2] else 0
    assert 0 <= safe_secondary <= safe <= count and safe_secondary <= best[2]
    return length, count, count - safe, best[1], best[2], best[2] - safe_secondary


def self_check():
    rng = random.Random(20261220)
    for n in range(2, 9):
        candidates = tuple(combinations(range(n), 2))
        for _ in range(40):
            train = {e for e in candidates if rng.randrange(3) == 0}
            actual = {e for e in candidates if rng.randrange(5) == 0}
            qualified = rng.randrange(1 << n)
            vulnerable = rng.randrange(1 << n) & qualified
            lists = []
            for chosen in range(1 << n):
                if any(chosen >> a & chosen >> b & 1 for a, b in train):
                    continue
                score = ((chosen & qualified).bit_count() - bool(chosen & vulnerable))
                exposed = any(chosen >> a & chosen >> b & 1 for a, b in actual)
                lists.append((chosen.bit_count(), score, exposed))
            length = max(size for size, _, _ in lists)
            longest = [(score, exposed) for size, score, exposed in lists if size == length]
            best_score = max(score for score, _ in longest)
            optimal = [flag for score, flag in longest if score == best_score]
            truth = length, len(longest), sum(flag for _, flag in longest), best_score, len(optimal), sum(optimal)
            assert compare(n, train, actual, qualified, vulnerable) == truth


def read_ranks(path, names, criteria, required):
    cases = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            case = cases[row["DataSet"], row["op"]]
            method = row["method"]
            assert method in required and method not in case
            case[method] = [int(row[criterion]) for criterion in criteria]
    datasets = defaultdict(list)
    for (dataset, _), rows in cases.items():
        if rows.keys() == required:
            datasets[dataset].append([rows[method] for method in names])
    return [np.array(datasets[key], dtype=np.int64).transpose(0, 2, 1) for key in sorted(datasets)]


def training_masks(ranks, positions):
    counts = []
    for block in ranks:
        reduced = block[:, :, positions]
        counts.append((reduced[..., None] > reduced[:, :, None, :]).sum(axis=0))
    counts = np.stack(counts)
    combined = counts.sum(axis=0)
    totals = combined.sum(axis=-1)
    count_cases = sum(len(block) for block in ranks)
    first, second = np.array(list(permutations(range(len(positions)), 2))).T
    original = (totals[:, second] - totals[:, first]).T
    qualify_vectors = 4 * original - count_cases
    eligible = (qualify_vectors >= 0).any(axis=1)
    first, second = first[eligible], second[eligible]
    qualify_vectors = qualify_vectors[eligible]
    qualified = qualify_vectors.sum(axis=1) >= 0

    # Criterion sums suffice because the secondary reader weights all criteria equally.
    initial = original[eligible].sum(axis=1)
    addition_by_dataset = (counts[:, :, second, :] - counts[:, :, first, :]).sum(axis=1)
    addition = addition_by_dataset.sum(axis=0)
    fixed_minimum = addition.min(axis=1)
    # Minimum over the choice of the alternate for each base and exceptional dataset.
    # Allowing the original template again contributes only existing fixed placements.
    exceptional_minimum = np.minimum(
        fixed_minimum,
        (addition[None] - addition_by_dataset + addition_by_dataset.min(axis=2, keepdims=True))
        .min(axis=(0, 2)),
    )
    vulnerable = {
        "fixed": mask_of(np.flatnonzero(qualified & (initial + fixed_minimum <= 0))),
        "exception": mask_of(np.flatnonzero(qualified & (initial + exceptional_minimum <= 0))),
    }
    return first, second, qualify_vectors, mask_of(np.flatnonzero(qualified)), vulnerable, count_cases


def observed_edges(ranks, positions, first, second, qualify):
    # Recompute the archived test edges independently after constructing training masks.
    restored = sum((block[..., None] > block[:, :, None, :]).sum(axis=(0, 3)) for block in ranks)
    totals = restored[:, positions]
    leads = (totals[:, second] - totals[:, first]).T
    lost = []
    for i, (q, b) in enumerate(zip(qualify, leads)):
        corner = np.any(b[q >= 0] <= 0)
        high = np.flatnonzero(q > 0)
        low = np.flatnonzero(q < 0)
        boundary = np.any(b[low, None] * q[high] <= b[high] * q[low, None])
        if corner or boundary:
            lost.append(i)
    return set(combinations(lost, 2))


def one_view(task):
    args, view, rows, reference, digests = task
    meta = json.loads((args.bundle / "results" / (view + ".json")).read_text())
    names, criteria = meta["names"], meta["criteria"]
    stem, top = view.rsplit("_", 1)
    data_path = args.inputs / f"{stem}_performance_top{top}.csv"
    assert sha256(data_path.read_bytes()).hexdigest() == digests[f"inputs/{data_path.name}"]["sha256"]
    required = set(names) | ({"CPA"} if view.startswith("genetic") else set())
    ranks = read_ranks(data_path, names, criteria, required)
    assert [row["entrant"] for row in rows] == names
    output = []
    for idx, row in enumerate(rows):
        positions = [i for i in range(len(names)) if i != idx]
        first, second, q, qualified, vulnerable, case_count = training_masks(ranks, positions)
        n = int(row["eligible"])
        assert len(first) == len(second) == n and case_count == meta["summary"]["n"]
        graph = json.loads((args.graphs / f"{view}_{idx}.json").read_text())
        actual = observed_edges(ranks, positions, first, second, q)
        assert actual == set(map(tuple, graph["actual"])) and len(actual) == int(row["observed"])
        for policy in POLICIES:
            train = set(map(tuple, graph[policy]["edges"]))
            assert len(train) == int(row[f"{policy}_edges"])
            length, count, hit, score, optima, exposed = compare(n, train, actual, qualified, vulnerable[policy])
            key = view, row["entrant"], policy
            assert (length, count, hit) == reference[key]
            assert length == int(row[f"{policy}_length"])
            output.append(dict(view=view, entrant=row["entrant"], policy=policy, length=length,
                               equal_qualified_vertices=qualified.bit_count(),
                               equal_vulnerable_vertices=vulnerable[policy].bit_count(),
                               equal_secondary_score=score, equal_optimal=optima, equal_exposed=exposed,
                               length_optimal=count, length_exposed=hit))
    print(f"{view}: verified {len(output)} rows", flush=True)
    return output


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("bundle", "graphs", "inputs", "work"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    groups = defaultdict(list)
    with (args.graphs / "held.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["view"]].append(row)
    reference = {}
    with (args.bundle / "reader_templates" / "frequencies.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            reference[row["view"], row["entrant"], row["policy"]] = tuple(
                int(row[key]) for key in ("length", "optimal", "exposed")
            )
    digests = json.loads((args.bundle / "sources.json").read_text())
    self_check()
    tasks = [(args, view, rows, reference, digests) for view, rows in groups.items()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = [row for group in pool.map(one_view, tasks) for row in group]
    assert len(records) == len(reference) == 284
    summary = []
    for policy in POLICIES:
        trials = [row for row in records if row["policy"] == policy]
        for field in ("length", "equal"):
            shares = [Fraction(row[f"{field}_exposed"], row[f"{field}_optimal"]) for row in trials]
            expected = sum(shares)
            summary.append(dict(
                analysis_date="2026-12-20", analysis_type="exploratory", policy=policy,
                objective=field, trials=len(trials), some=sum(s > 0 for s in shares),
                every=shares.count(1), uniform_expected_count=str(expected),
                uniform_expected_decimal=f"{float(expected):.12f}",
                longest_total=sum(row["length"] for row in trials),
                equal_secondary_score_total=(sum(row["equal_secondary_score"] for row in trials)
                                             if field == "equal" else ""),
            ))
    write_csv(args.work / "trials.csv", records)
    write_csv(args.work / "summary.csv", summary)
    for row in summary:
        print(row, flush=True)


if __name__ == "__main__":
    main()
