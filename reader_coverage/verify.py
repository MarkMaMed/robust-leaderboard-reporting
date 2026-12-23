#!/usr/bin/env python3
"""Independently rerank the public tables and certify robust coverage bounds."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from itertools import permutations, product
import json
from operator import index
from pathlib import Path
import subprocess
import sys

import numpy as np

from solve import (
    DOMAINS, MODES, POLICIES, REGIMES, array, comparison_pairs, departure,
    index_edge, integer, keys, load_case, read_json, require, selection, weight_vector,
)


def dot(left, right):
    total = 0
    for a, b in zip(left, right, strict=True):
        require(not isinstance(a, (bool, np.bool_)) and not isinstance(b, (bool, np.bool_)),
                "boolean in an integer dot product")
        total += index(a) * index(b)
    return total


def check_inputs(bundle, inputs):
    sources = read_json(bundle / "sources.json")
    selected = {Path(name).name: spec["sha256"] for name, spec in sources.items()
                if name.startswith("inputs/") and "_performance_top" in name}
    assert len(selected) == 12
    for name, digest in selected.items():
        assert sha256((inputs / name).read_bytes()).hexdigest() == digest
    return sorted(name.replace("_performance_top", "_").removesuffix(".csv") for name in selected)


def verify_shared_witnesses(common, ranks, sums):
    """Check raw-order realizability via threshold sums and exact integer weights."""
    n, g, m = ranks.shape
    require(n > 0 and g > 0 and m >= 2 and np.issubdtype(ranks.dtype, np.integer)
            and sums.shape == (m + 1, g, m) and np.issubdtype(sums.dtype, np.integer),
            "invalid rank and sum tensors")
    space = common["space"]
    require(space in DOMAINS, "invalid weight domain")
    pairs = comparison_pairs(common["pairs"], m, "common pairs")
    witnesses, frontier = set(), {}
    for policy in POLICIES:
        rows = array(common["results"][policy]["witnesses"], None, "common witnesses")
        for raw in rows:
            i, j, drop, weights, shifts = array(raw, 5, "common witness")
            i, j = index_edge([i, j], len(pairs), "common witness edge")
            endpoints = pairs[i] + pairs[j]
            departure(drop, m, pairs, (i, j), policy, "common exit")
            require(shifts is not None or drop >= 0, "common witness requires entry or exit")
            weights = weight_vector(weights, g, space, "common weights")
            mass = sum(weights)
            if shifts is not None:
                shifts = [[integer(v, -n, n, "common shift") for v in array(row, 2, "common shift row")]
                          for row in array(shifts, g, "common shift rows")]
            key = (i, j, drop, tuple(weights), None if shifts is None else tuple(map(tuple, shifts)))
            if key in witnesses:
                continue
            witnesses.add(key)
            a, b, c, d = endpoints
            if shifts is None:
                shifts = [[0, 0]] * g
            else:
                if (i, j) not in frontier:
                    first, second, third, fourth = (ranks[:, :, at] for at in endpoints)
                    cuts = ranks[:, :, endpoints]
                    x = (second[..., None] > cuts).astype(np.int8) - (first[..., None] > cuts)
                    y = (fourth[..., None] > cuts).astype(np.int8) - (third[..., None] > cuts)
                    x_min, y_min = x.min(axis=2), y.min(axis=2)
                    tradeoff = ~((x == x_min[..., None]) & (y == y_min[..., None])).any(axis=2)
                    # Every tradeoff has the two increment-by-one choices. Each can be
                    # assigned independently per case and criterion.
                    assert (((x == x_min[..., None]) & (y == y_min[..., None] + 1)).any(axis=2) | ~tradeoff).all()
                    assert (((x == x_min[..., None] + 1) & (y == y_min[..., None])).any(axis=2) | ~tradeoff).all()
                    frontier[i, j] = x_min.sum(axis=0), y_min.sum(axis=0), tradeoff.sum(axis=0)
                x_min, y_min, capacity = frontier[i, j]
                shift_x, shift_y = np.asarray(shifts, dtype=np.int64).T
                step = shift_x - x_min
                require(((0 <= step) & (step <= capacity)).all()
                        and np.array_equal(shift_y, y_min + capacity - step),
                        "common shift is not on the integer rank frontier")
            before, after = sums[0], sums[drop + 1]
            for first, second, shift in ((a, b, 0), (c, d, 1)):
                require(4 * dot(weights, before[:, second] - before[:, first]) >= n * mass,
                        "common witness direction does not qualify at its original weights")
                after_gap = after[:, second] - after[:, first] + [r[shift] for r in shifts]
                require(dot(weights, after_gap) <= 0,
                        "common witness direction retains a positive lead after the update")
    return len(witnesses)


def explicit_reference_releases(ranks, totals, eligible, pairs, policy):
    """Score every withdrawal and a last-place entrant or a tie to each survivor."""
    a, b = np.asarray(pairs).T
    _, _, m = ranks.shape
    releases = {}
    for drop in range(-1, m if policy == "both" else 0):
        survives = eligible & (a != drop) & (b != drop)
        lead = totals[drop + 1].sum(axis=0)
        lead = lead[b] - lead[a]
        release_rows = {-1: survives & (lead > 0)}
        for tie in range(m):
            if tie == drop:
                continue
            precedes = (ranks[:, :, tie, None] < ranks).sum(axis=(0, 1))
            release_rows[tie] = survives & (lead + precedes[b] - precedes[a] > 0)
        releases[drop] = (survives, release_rows)
    return releases


def exact_quotas(releases):
    rows = set()
    for survives, release_rows in releases.values():
        all_survivors = sum(1 << int(i) for i in np.flatnonzero(survives))
        lost_somewhere = survives & ~np.logical_and.reduce(list(release_rows.values()))
        masks = {all_survivors ^ (1 << int(i)) for i in np.flatnonzero(lost_somewhere)}
        rows.update(masks or {all_survivors})
    return sorted(mask for mask in rows if not any(row != mask and row & mask == row for row in rows))


def verify_view(task):
    bundle, inputs, reader_graphs, records, tag = task
    sys.path[:0] = [str(bundle), str(bundle / "entrant")]
    from nonedges import raw_ranks, rerank, transform, verify_view as verify_nonedges
    from live.verify import IntegerProof

    path_a, path_b = tag.rsplit("_", 1)
    ranks, methods, incomplete = raw_ranks(inputs / f"{path_a}_performance_top{path_b}.csv", tag)
    n, g, m = ranks.shape
    totals = rerank(ranks)
    verified = []
    for space in DOMAINS:
        shared = None
        for policy in POLICIES:
            common, _, edges, lengths = load_case(bundle, reader_graphs, tag, space, policy, n, g)
            if shared is None:
                shared = common
            require(common == shared, f"{tag}: common graph changed between release policies")
            assert common["names"] == methods
            gaps = totals[0, :, None, :] - totals[0, :, :, None]
            candidates = list(permutations(range(m), 2))
            expected = [
                [a, b] for a, b in candidates if transform(4 * gaps[:, a, b] - n, space).max() >= 0
            ]
            assert expected == common["pairs"]
            original = np.asarray([gaps[:, a, b].sum() for a, b in common["pairs"]])
            equal = 4 * original >= n * g
            releases = explicit_reference_releases(ranks, totals, equal, common["pairs"], policy)
            quotas = exact_quotas(releases)
            for mode in MODES:
                record = records[space, policy, mode]
                label = f"{tag}.{space}.{policy}.{mode}"
                integer(record["equal_eligible"], 0, len(equal), f"{label}: equal-eligible count")
                integer(record["length"], 0, len(equal), f"{label}: length")
                require(record["equal_eligible"] == equal.sum() and record["length"] == lengths[mode],
                        f"{label}: cardinality differs")
                require(record["quota_masks_hex"] == [hex(mask) for mask in quotas], f"{label}: quota masks differ")
                proof = IntegerProof(len(equal), edges[mode])
                length_nodes = proof.rule_out([(proof.universe, lengths[mode] + 1)])
                row = dict(view=tag, space=space, update=policy, mode=mode,
                           ideal_length=lengths[mode], length_nodes=length_nodes, eligible=len(equal))
                for regime in REGIMES:
                    result = record[regime]
                    chosen, reported = validate_result(result, len(equal), m, policy, edges[mode], label + "." + regime)
                    length_quota = []
                    if regime == "longest":
                        require(len(chosen) == lengths[mode], f"{label}: selection is not a longest list")
                        length_quota = [(proof.universe, lengths[mode])]
                    else:
                        require(equal[chosen].all(), f"{label}: selection fails equal-weight qualification")
                    releasable = {
                        (drop, tie): int(valid[chosen].sum())
                        for drop, (_, rows) in releases.items() for tie, valid in rows.items()
                    }
                    minimum = min(releasable.values())
                    require(minimum == result["minimum"], f"{label}: minimum coverage differs")
                    require(set(reported) == {drop for (drop, tie), observed in releasable.items()
                                              if observed == minimum},
                            f"{label}: worst release exits differ")
                    for drop, tie in reported.items():
                        require(releasable.get((drop, tie)) == minimum, f"{label}: incorrect worst release")
                    masks = [(mask, minimum + 1) for mask in quotas]
                    row[regime] = minimum
                    row[f"{regime}_nodes"] = proof.rule_out(length_quota + masks)
                    row[f"{regime}_tested_releases"] = len(releasable)
                proof.partition.cache_clear()
                verified.append(row)
        common = shared
        witness_count = verify_shared_witnesses(common, ranks, totals)
        print(tag, space, witness_count, "verified common positive witnesses", flush=True)
        for regime in REGIMES:
            for policy in POLICIES:
                chosen = records[space, policy, "common"][regime]["indices"]
                common["results"][policy].update(chosen=chosen, one=len(chosen))
            for row in verify_nonedges(common, tag, space, ranks, methods, incomplete, totals):
                destination = next(result for result in verified
                                   if (result["space"], result["update"], result["mode"])
                                   == (space, row["policy"], "common"))
                for key in ("certified_pairs", "release_contexts", "single_loss_exclusions",
                            "integer_separations"):
                    destination[f"{regime}_{key}"] = row[key]
        for row in verified:
            if row["space"] == space and row["mode"] == "common":
                row["unique_common_witnesses_for_view_space"] = witness_count
    print(tag, "verified objective values and integer upper bounds", flush=True)
    return verified


def read_solutions(path, tags):
    by_tag = {tag: {} for tag in tags}
    expected = set(product(DOMAINS, POLICIES, MODES))
    fields = ("view", "space", "update", "mode", "length", "equal_eligible", "quota_masks_hex", *REGIMES)
    for record in array(read_json(path), len(tags) * len(expected), "solution table"):
        keys(record, fields, "solution row")
        tag, *setting = (record[field] for field in ("view", "space", "update", "mode"))
        require(all(type(x) is str for x in (tag, *setting)), "solution row identity")
        key = tuple(setting)
        require(tag in by_tag and key in expected, "unknown solution row identity")
        require(key not in by_tag[tag], f"{tag}.{key}: duplicate solution row")
        by_tag[tag][key] = record
    require(all(set(records) == expected for records in by_tag.values()), "missing solution row")
    return by_tag


def validate_result(result, size, m, policy, edges, label):
    keys(result, ("minimum", "indices", "worst"), label)
    chosen = selection(result["indices"], size, edges, f"{label}: indices")
    integer(result["minimum"], 0, len(chosen), f"{label}: minimum")
    reported = {}
    for case in array(result["worst"], None, f"{label}: worst releases"):
        keys(case, ("exit", "tied_to"), f"{label}: release")
        drop = integer(case["exit"], -1, m - 1 if policy == "both" else -1, f"{label}: exit")
        tie = integer(case["tied_to"], -1, m - 1, f"{label}: tie")
        require(drop == -1 or tie != drop, f"{label}: tie to the withdrawn incumbent")
        require(drop not in reported, f"{label}: duplicate worst exit")
        reported[drop] = tie
    require(reported, f"{label}: missing worst release")
    return chosen, reported


def check_csv(path, identity, expected):
    remaining = set(expected)
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        columns = [*identity, *next(iter(expected.values()))]
        require(reader.fieldnames == columns, f"{path.name}: columns differ")
        for row in reader:
            key = tuple(row[field] for field in identity)
            require(key in remaining, f"{path.name}: unexpected or duplicate row {key}")
            remaining.remove(key)
            require(None not in row and all(v is not None for v in row.values()), f"{path.name}: malformed row")
            for field, value in expected[key].items():
                require(row[field] == str(value), f"{path.name}: {key} {field} differs")
    require(not remaining, f"{path.name}: missing rows")


def verify_results(bundle, inputs, reader_graphs, tags, results, worker_count):
    solution = read_solutions(results / "solutions.json", tags)
    tasks = [(bundle, inputs, reader_graphs, solution[tag], tag) for tag in tags]
    with ProcessPoolExecutor(max_workers=worker_count) as workers:
        rows = [row for group in workers.map(verify_view, tasks) for row in group]

    assert len(rows) == 96
    index_rows = {(r["view"], r["space"], r["update"], r["mode"]): r for r in rows}
    assert len(index_rows) == 96
    view_rows = {}
    for (tag, space, policy, mode), row in index_rows.items():
        record = solution[tag][space, policy, mode]
        entry = view_rows.setdefault((tag, space, policy), {
            "eligible": row["eligible"], "equal_eligible": record["equal_eligible"],
        })
        require(entry["eligible"] == row["eligible"] and entry["equal_eligible"] == record["equal_eligible"],
                f"{tag}: reader modes disagree on eligibility")
        entry[f"{mode}_length"] = row["ideal_length"]
        entry.update({f"{mode}_{regime}": row[regime] for regime in REGIMES})
    check_csv(results / "views.csv", ("view", "space", "update"), view_rows)

    sums = Counter()
    for row in rows:
        setting = tuple(row[key] for key in ("space", "update", "mode"))
        for name in ("ideal_length", *REGIMES):
            sums[setting, name] += row[name]
    totals = {
        key: {"length": sums[key, "ideal_length"], **{regime: sums[key, regime] for regime in REGIMES}}
        for key in product(DOMAINS, POLICIES, MODES)
    }
    check_csv(results / "totals.csv", ("space", "update", "mode"), totals)
    # Preserve the existing published verification JSON schema.
    for row in rows:
        del row["eligible"]
    (results / "verification.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print("Verified raw equal-weight releases, common graph certificates and exact upper bounds for all 96 cases.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("bundle", "inputs", "reader-graphs"):
        parser.add_argument(f"--{arg}", type=lambda name: Path(name).resolve(), required=True)
    parser.add_argument("--results", type=lambda name: Path(name).resolve(), required=True, action="append",
                        help="Result directory to verify; repeat to reuse the same graph verification.")
    parser.add_argument("--workers", type=int, default=4)
    opts = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python assertions")
    tags = check_inputs(opts.bundle, opts.inputs)
    try:
        subprocess.run([
            sys.executable, "-B", str(opts.bundle / "readers" / "verify.py"),
            "--bundle", str(opts.bundle), "--inputs", str(opts.inputs),
            "--output", str(opts.reader_graphs), "--workers", str(opts.workers),
        ], check=True)
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f"Across-reader graph verification failed (exit status {exc.returncode}).\n")
    for results in opts.results:
        print(f"Verifying coverage results in {results}", flush=True)
        verify_results(opts.bundle, opts.inputs, opts.reader_graphs, tags, results, opts.workers)


if __name__ == "__main__":
    main()
