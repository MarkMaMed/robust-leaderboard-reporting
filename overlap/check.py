"""Split cross-reader-only edges by joint qualification and audit graph optima."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import permutations
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

MODES = ("common", "disjoint_only", "overlap_only", "across")
DOMAINS = ("simplex", "near")
POLICIES = ("both", "addition")


def overlap(a, b):
    # Clip the simplex by the first qualification inequality. Its vertices
    # are qualifying axes and the crossings of simplex edges with a.x = 0.
    if any(x >= 0 and y >= 0 for x, y in zip(a, b)):
        return True
    return any(
        a[i] * b[j] - a[j] * b[i] >= 0
        for i, x in enumerate(a) if x > 0
        for j, y in enumerate(a) if y < 0
    )


def overlap_reverse(a, b):
    # Independent test after the axis check: the two strict opposite sign
    # types must straddle the nonnegative quadrant, including a touching chord.
    if max(map(min, a, b)) >= 0:
        return True
    return any(
        x * v >= y * u
        for x, y in zip(a, b) if x > 0 > y
        for u, v in zip(a, b) if u < 0 < v
    )


def initialization(bundle, output):
    global B, O, graphs, base_lists, coverage, blocks, IntegerProof
    B, O = bundle, output
    sys.path[:0] = [str(B), str(B / "reader_coverage"), str(B / "blocks")]
    import solve as coverage
    import run as blocks
    from live.verify import IntegerProof
    graphs = B / "reader_coverage/reader-graphs"
    base_lists = {
        (doc["view"], doc["space"], doc["update"], doc["mode"]): doc
        for doc in coverage.read_json(B / "reader_coverage/results/solutions.json")
    }


def exact_release_masks(active, pairs, rank_sums, counts, policy):
    # Build explicit equal-weight no-entrant and tied-copy releases from
    # archived per-case rank comparison totals, with surviving endpoints.
    leaders, trailers = np.asarray(pairs).T
    m = len(rank_sums)
    masks = set()
    for drop in range(-1, m if policy == "both" else 0):
        survived = active & (leaders != drop) & (trailers != drop)
        before = rank_sums if drop < 0 else rank_sums - counts[:, drop]
        for entrant in [-1] + [i for i in range(m) if i != drop]:
            after = before if entrant < 0 else before + counts[:, entrant]
            valid = survived & (after[trailers] > after[leaders])
            masks.add(sum(1 << int(i) for i in np.flatnonzero(valid)))
    return masks


def prove(tag, space, policy, mode, pairs, edges, active, quota, release, baseline, lengths):
    n = len(pairs)
    if mode in ("common", "across"):
        record = base_lists[tag, space, policy, mode]
        length = lengths[mode]
        chosen = baseline[mode]
        assert record["length"] == length
    else:
        chosen = blocks.solve(O / "independent", pairs, edges)["chosen"]
        length = len(chosen)
    coverage.selection(chosen, n, edges, f"{tag} {mode} maximum length")
    proof = IntegerProof(n, edges)
    proof.rule_out([(proof.universe, length + 1)])
    result = {"length": length, "coverage": None, "conditional": None}
    certificate = {"maximum_length": chosen}
    for objective, old_objective in (("coverage", "coverage"), ("conditional", "longest")):
        target = length if objective == "conditional" else None
        if mode in ("common", "across"):
            selected = record[old_objective]["indices"]
            value = record[old_objective]["minimum"]
        else:
            allowed = active if target is None else np.ones(n, dtype=bool)
            selected, value = coverage.optimize(n, edges, quota, allowed, target)
        coverage.selection(selected, n, edges, f"{tag} {mode} {objective}")
        assert all(active[i] for i in selected) if target is None else len(selected) == target
        mask = sum(1 << int(i) for i in selected)
        assert min((mask & release_mask).bit_count() for release_mask in release) == value
        assert min((mask & quota_mask).bit_count() for quota_mask in quota) == value
        requirements = [(m, value + 1) for m in quota]
        if target is not None:
            requirements.append((proof.universe, target))
        proof.rule_out(requirements)
        result[objective] = value
        certificate[objective] = selected
    proof.partition.cache_clear()
    return result, certificate


def analyze(job):
    tag, space, policy = job
    info = json.loads((B / "results" / f"{tag}.json").read_text(encoding="utf-8"))
    with np.load(B / "results" / f"{tag}.npz") as data:
        tensor = data["C"].astype(np.int64)
    g, m, _ = tensor.shape
    n = info["summary"]["n"]
    common, across, graphs_for_case, lengths = coverage.load_case(B, graphs, tag, space, policy, n, g)
    assert common["names"] == info["names"] and len(common["names"]) == m
    pairs = common["pairs"]
    ranks = tensor.sum(axis=2)
    a, b = np.asarray(pairs).T
    q = (4 * (ranks[:, b] - ranks[:, a]) - n).T
    active = q.sum(axis=1) >= 0
    all_pairs = tuple(permutations(range(m), 2))
    lead_forms = [tuple(int(4 * (ranks[j, b] - ranks[j, a]) - n) for j in range(g)) for a, b in all_pairs]
    if space == "near":
        # w = 3/(4g) + x/4. The transformed coordinates are integers.
        lead_forms = [tuple(3 * sum(row) + g * value for value in row) for row in lead_forms]
    assert [list(p) for p, form in zip(all_pairs, lead_forms) if max(form) >= 0] == pairs
    forms = [form for form in lead_forms if max(form) >= 0]
    same = graphs_for_case["common"]
    different = graphs_for_case["across"]
    assert all(overlap(forms[i], forms[j]) for i, j in same)
    partition = {"disjoint": set(), "overlap": set()}
    for i, j in different - same:
        x, y = forms[i], forms[j]
        shared = overlap(x, y)
        assert shared == overlap(y, x) == overlap_reverse(x, y)
        category = "overlap" if shared else "disjoint"
        partition[category].add((i, j))
        if not shared:
            assert not (active[i] and active[j])
    assert len(partition["disjoint"]) + len(partition["overlap"]) == len(different) - len(same)

    counts = tensor.sum(axis=0)
    sums = counts.sum(axis=1)
    _, quota = coverage.reference_masks(active, pairs, sums, counts, policy)
    reference = exact_release_masks(active, pairs, sums, counts, policy)
    baseline = {"common": common["results"][policy]["chosen"], "across": across["union_list"]}
    choices = {
        "common": same,
        "disjoint_only": same | partition["disjoint"],
        "overlap_only": same | partition["overlap"],
        "across": different,
    }
    row = dict(view=tag, space=space, update=policy, eligible=len(pairs), equal_eligible=int(active.sum()),
               common_edges=len(same), across_edges=len(different),
               disjoint_edges=len(partition["disjoint"]), overlap_edges=len(partition["overlap"]))
    lists = {}
    for mode in MODES:
        metrics, lists[mode] = prove(tag, space, policy, mode, pairs, choices[mode],
                                     active, quota, reference, baseline, lengths)
        row.update({f"{mode}_{name}": value for name, value in metrics.items()})
    assert row["disjoint_only_coverage"] == row["common_coverage"]
    assert row["overlap_only_coverage"] == row["across_coverage"]
    document = {"partition": {key: sorted(edges) for key, edges in partition.items()}, "lists": lists}
    (O / f"{tag}.{space}.{policy}.json").write_text(json.dumps(document, separators=(",", ":")) + "\n",
                                                   encoding="utf-8")
    print(tag, space, policy, *(row[f"{mode}_length"] for mode in MODES), flush=True)
    return row


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ("bundle", "output"):
        parser.add_argument("--" + field, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=DOMAINS)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if not __debug__ or args.workers < 1:
        parser.error("Enable assertions and use at least one worker")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "tmp").mkdir(exist_ok=True)
    os.environ["TMPDIR"] = str(args.output / "tmp")
    os.environ["XDG_CACHE_HOME"] = str(args.output / "tmp")
    initialization(args.bundle, args.output)
    binary = args.output / "independent"
    subprocess.run(["g++", "-O3", "-std=c++17", B / "templates/independent.cpp", "-o", binary], check=True)
    jobs = [(tag, space, policy) for space in args.domains for policy in args.policies for tag in blocks.VIEWS]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as executor:
            rows = list(executor.map(analyze, jobs))
    else:
        rows = list(map(analyze, jobs))
    coverage.write_rows(O / "views.csv", rows)
    totals = []
    for space in args.domains:
        for policy in args.policies:
            view_rows = [r for r in rows if r["space"] == space and r["update"] == policy]
            summary = dict(space=space, update=policy, **{
                key: sum(r[key] for r in view_rows)
                for key in view_rows[0] if key not in {"view", "space", "update"}
            })
            totals.append(summary)
            print(json.dumps(summary), flush=True)
    coverage.write_rows(O / "totals.csv", totals)


if __name__ == "__main__":
    main()

