#!/usr/bin/env python3
"""Optimize reference coverage on the per-reader and across-reader entry graphs."""

import argparse
from collections import defaultdict
import csv
import gzip
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


DOMAINS = ("simplex", "near")
POLICIES = ("addition", "both")
MODES = ("common", "across")
REGIMES = ("coverage", "longest")


def require(condition, label):
    if not condition:
        raise ValueError(f"Invalid certificate: {label}")


def integer(value, low, high, label):
    require(type(value) is int and value >= low and (high is None or value <= high), label)
    return value


def array(value, length, label):
    require(type(value) is list and (length is None or len(value) == length), label)
    return value


def keys(value, fields, label):
    require(type(value) is dict and set(value) == set(fields), label)
    return value


def unique_object(entries):
    result = {}
    for key, value in entries:
        require(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def reject_number(value):
    raise ValueError(f"Invalid certificate: noninteger JSON number {value!r}")


def read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=unique_object, parse_float=reject_number,
                         parse_constant=reject_number)


def weight_vector(raw, g, space, label):
    weights = [integer(w, 0, None, label) for w in array(raw, g, label)]
    mass = sum(weights)
    require(mass > 0, f"{label}: zero mass")
    require(space != "near" or 4 * g * min(weights) >= 3 * mass,
            f"{label}: outside the near-equal domain")
    return weights


def index_edge(raw, size, label):
    u, v = [integer(i, 0, size - 1, label) for i in array(raw, 2, label)]
    require(u < v, f"{label}: endpoints must be distinct and increasing")
    return u, v


def departure(value, m, pairs, edge, policy, label):
    drop = integer(value, -1, m - 1, label)
    require(drop == -1 or policy == "both", f"{label}: exit forbidden by release policy")
    require(drop not in pairs[edge[0]] + pairs[edge[1]], f"{label}: exit removes an endpoint")
    return drop


def selection(raw, size, edges, label):
    chosen = [integer(i, 0, size - 1, label) for i in array(raw, None, label)]
    selected = set(chosen)
    require(len(selected) == len(chosen), f"{label}: duplicate index")
    require(all(a not in selected or b not in selected for a, b in edges),
            f"{label}: selection contains a conflict")
    return chosen


def comparison_pairs(raw, m, label):
    pairs = []
    for row in array(raw, None, label):
        a, b = [integer(i, 0, m - 1, label) for i in array(row, 2, label)]
        require(a != b, f"{label}: equal endpoints")
        pairs.append((a, b))
    require(len(set(pairs)) == len(pairs), f"{label}: duplicate comparisons")
    return pairs


def load_case(bundle, reader_graphs, tag, space, policy, n, g):
    label = f"{tag}.{space}.{policy}"
    common = read_json(bundle / "entrant" / f"{tag}.{space}.json.gz")
    across = read_json(reader_graphs / f"{label}.json.gz")
    keys(common, ("tag", "space", "names", "pairs", "results", "stats"), f"{label}: common graph")
    keys(across, ("summary", "pairs", "union", "separate", "union_list", "separate_list", "keep"),
         f"{label}: across graph")
    require((common["tag"], common["space"]) == (tag, space), f"{label}: common graph identity")
    names = array(common["names"], None, f"{label}: names")
    require(all(type(x) is str and x for x in names) and len(set(names)) == len(names),
            f"{label}: invalid or duplicate method name")
    m = len(names)
    pairs = comparison_pairs(common["pairs"], m, f"{label}: common pairs")
    size = len(pairs)
    require(comparison_pairs(across["pairs"], m, f"{label}: across pairs") == pairs,
            f"{label}: direction order differs")
    common_policy = keys(common["results"], ("deletion", *POLICIES), f"{label}: release policies")[policy]
    keys(common_policy, ("eligible", "zero", "one", "greedy", "edges", "nodes", "witnesses", "risky", "chosen"),
         f"{label}: common release result")
    summary = keys(across["summary"], (
        "view", "space", "update", "eligible", "reader_edges", "union_edges", "independent_edges",
        "reader_length", "union_length", "independent_length", "union_on_stored", "keep",
        "contexts", "corners", "nodes", "splits"), f"{label}: across summary")
    require((summary["view"], summary["space"], summary["update"]) == (tag, space, policy),
            f"{label}: across graph identity")
    for field in ("eligible", "zero", "one", "greedy"):
        integer(common_policy[field], 0, size, f"{label}: common {field}")
    integer(common_policy["nodes"], 0, None, f"{label}: common nodes")
    require(common_policy["eligible"] == size, f"{label}: common eligible count")
    stats_fields = ("fallbacks", "profiles", "searches", "boxes", "max_boxes", "root_only")
    for field, value in keys(common["stats"], stats_fields, f"{label}: common statistics").items():
        integer(value, 0, None, f"{label}: common {field}")
    for field in ("contexts", "corners", "nodes", "splits"):
        integer(summary[field], 0, None, f"{label}: across {field}")

    edges = {"common": set(), "across": set()}
    for raw in array(common_policy["witnesses"], None, f"{label}: common witnesses"):
        u, v, _, _, _ = array(raw, 5, f"{label}: common witness")
        edge = index_edge([u, v], size, f"{label}: common witness edge")
        require(edge not in edges["common"], f"{label}: duplicate common edge")
        edges["common"].add(edge)
    for raw in array(across["union"], None, f"{label}: union witnesses"):
        u, v, drop, first, second, steps = array(raw, 6, f"{label}: union witness")
        edge = index_edge([u, v], size, f"{label}: union witness edge")
        departure(drop, m, pairs, edge, policy, f"{label}: union exit")
        weight_vector(first, g, space, f"{label}: union first weights")
        weight_vector(second, g, space, f"{label}: union second weights")
        for step in array(steps, g, f"{label}: union steps"):
            integer(step, 0, n, f"{label}: union step")
        require(edge not in edges["across"], f"{label}: duplicate union edge")
        edges["across"].add(edge)
    separate_rows = array(across["separate"], None, f"{label}: separate edges")
    separate = {index_edge(e, size, f"{label}: separate edge") for e in separate_rows}
    require(len(separate) == len(separate_rows), f"{label}: duplicate separate edge")
    require(edges["common"] <= edges["across"] <= separate, f"{label}: inconsistent graph nesting")

    original = selection(common_policy["chosen"], size, edges["common"], f"{label}: common list")
    union = selection(across["union_list"], size, edges["across"], f"{label}: union list")
    separate_list = selection(across["separate_list"], size, separate, f"{label}: separate list")
    keep = selection(across["keep"], size, edges["across"], f"{label}: kept list")
    require(set(keep) <= set(original), f"{label}: kept list outside common list")
    require(common_policy["one"] == len(original), f"{label}: common length")
    expected = dict(eligible=size, reader_edges=len(edges["common"]), union_edges=len(edges["across"]),
                    independent_edges=len(separate), reader_length=len(original), union_length=len(union),
                    independent_length=len(separate_list), keep=len(keep),
                    union_on_stored=sum(e in edges["across"] for e in combinations(sorted(original), 2)))
    integer(common_policy["edges"], 0, size * (size - 1) // 2, f"{label}: common edge count")
    require(common_policy["edges"] == expected["reader_edges"], f"{label}: common edge count differs")
    for field, value in expected.items():
        observed = integer(summary[field], 0, None, f"{label}: summary {field}")
        require(observed == value, f"{label}: summary {field} differs")

    return common, across, edges, {"common": len(original), "across": len(union)}


def reference_masks(active, pairs, rank_sums, counts, policy):
    """Return reference-qualified survivors and individually erasable directions by exit."""
    leader, trailer = np.asarray(pairs).T
    contexts = []
    incumbent_count = len(rank_sums)
    for drop in range(-1, incumbent_count if policy == "both" else 0):
        updated = rank_sums if drop == -1 else rank_sums - counts[:, drop]
        surviving = active & (leader != drop) & (trailer != drop)
        erasable = updated[trailer] - updated[leader] - counts[leader, trailer] <= 0
        mask = sum(1 << int(i) for i in np.flatnonzero(surviving))
        risks = [int(i) for i in np.flatnonzero(surviving & erasable)]
        contexts.append((drop, mask, risks))
    quota_masks = minimal_masks(
        row for _, mask, risks in contexts for row in ([mask ^ (1 << i) for i in risks] or [mask])
    )
    return contexts, quota_masks


def minimal_masks(rows):
    minimal = []
    for mask in sorted(set(rows), key=lambda m: (m.bit_count(), m)):
        if all(previous & mask != previous for previous in minimal):
            minimal.append(mask)
    return sorted(minimal)


def optimize(n, edges, masks, allowed, target):
    rows, columns, entries, rhs = [], [], [], []

    def constrain(coefficients, upper):
        at = len(rhs)
        for j, coefficient in coefficients:
            rows.append(at)
            columns.append(j)
            entries.append(coefficient)
        rhs.append(upper)

    for a, b in sorted(edges):
        if allowed[a] and allowed[b]:
            constrain(((a, 1), (b, 1)), 1)
    for mask in masks:
        constrain([(i, -1) for i in range(n) if mask & (1 << i)] + [(n, 1)], 0)
    if target is not None:
        constrain(((i, -1) for i in range(n)), -target)

    matrix = coo_matrix((entries, (rows, columns)), shape=(len(rhs), n + 1)).tocsc()
    for presolve in (True, False):
        result = milp(
            np.r_[np.zeros(n), -1],
            integrality=np.ones(n + 1),
            bounds=Bounds(0, np.r_[allowed, n]),
            constraints=LinearConstraint(matrix, -np.inf, rhs),
            options={"mip_rel_gap": 0, "presolve": presolve},
        )
        if not result.success:
            continue
        candidate = np.rint(result.x).astype(np.int64)
        if np.any(matrix @ candidate > rhs) or np.any(candidate[:n] > allowed) or np.any(candidate < 0):
            continue
        return np.flatnonzero(candidate[:-1]).tolist(), int(candidate[-1])
    raise RuntimeError(f"MILP failed with target {target}: {result.message}")


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("bundle", "reader-graphs", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python assertions")
    tags = sorted(
        path.name.removesuffix(".simplex.both.json.gz")
        for path in args.reader_graphs.glob("*.simplex.both.json.gz")
    )
    assert len(tags) == 12
    args.output.mkdir(parents=True, exist_ok=True)
    audit, certificate = [], []
    sums = defaultdict(lambda: dict.fromkeys(("length", *REGIMES), 0))

    for tag in tags:
        with np.load(args.bundle / "results" / f"{tag}.npz") as data:
            pair_counts = data["C"].astype(np.int64)
        metadata = json.loads((args.bundle / "results" / f"{tag}.json").read_text())
        n, g = metadata["summary"]["n"], len(pair_counts)
        counts = pair_counts.sum(axis=0)
        rank_sums = counts.sum(axis=1)
        for space in DOMAINS:
            for policy in POLICIES:
                common, _, edges, lengths = load_case(args.bundle, args.reader_graphs, tag, space, policy, n, g)
                assert common["names"] == metadata["names"]
                pairs = common["pairs"]
                a, b = np.asarray(pairs).T
                active = 4 * (rank_sums[b] - rank_sums[a]) >= n * g
                contexts, masks = reference_masks(active, pairs, rank_sums, counts, policy)
                row = {"view": tag, "space": space, "update": policy, "eligible": len(pairs),
                       "equal_eligible": int(active.sum())}
                for mode in MODES:
                    row[f"{mode}_length"] = lengths[mode]
                    totals = sums[space, policy, mode]
                    totals["length"] += lengths[mode]
                    record = {"view": tag, "space": space, "update": policy, "mode": mode,
                              "length": lengths[mode], "equal_eligible": int(active.sum()),
                              "quota_masks_hex": [hex(mask) for mask in masks]}
                    for regime in REGIMES:
                        require_longest = regime == "longest"
                        allowed = np.ones(len(pairs), dtype=bool) if require_longest else active
                        target = lengths[mode] if require_longest else None
                        chosen, value = optimize(len(pairs), edges[mode], masks, allowed, target)
                        selected = sum(1 << i for i in chosen)
                        assert not require_longest or len(chosen) == target
                        assert all((selected >> a) & (selected >> b) & 1 == 0 for a, b in edges[mode])
                        worst = []
                        for drop, survivors, risks in contexts:
                            vulnerable = [i for i in risks if (selected >> i) & 1]
                            count = (selected & survivors).bit_count() - int(bool(vulnerable))
                            assert count >= value
                            if count == value:
                                worst.append(dict(exit=drop, tied_to=pairs[vulnerable[0]][1] if vulnerable else -1))
                        assert worst
                        record[regime] = dict(minimum=value, indices=chosen, worst=worst)
                        row[f"{mode}_{regime}"] = value
                        totals[regime] += value
                    certificate.append(record)
                assert row["common_coverage"] >= row["across_coverage"]
                audit.append(row)
                print(tag, space, policy, *(row[f"{mode}_{regime}"] for mode in MODES for regime in REGIMES),
                      flush=True)

    write_rows(args.output / "views.csv", audit)
    totals = [
        dict(space=space, update=policy, mode=mode, **result)
        for (space, policy, mode), result in sums.items()
    ]
    write_rows(args.output / "totals.csv", totals)
    (args.output / "solutions.json").write_text(json.dumps(certificate, separators=(",", ":")) + "\n",
                                               encoding="utf-8")
    for row in totals:
        print(row)


if __name__ == "__main__":
    main()
