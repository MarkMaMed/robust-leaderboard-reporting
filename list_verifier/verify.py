"""Rebuild the no-anchor conflict graphs and verify their optima independently."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from csv import DictReader, DictWriter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array


def rebuild_tensor(input_file, names, tag):
    table = pd.read_csv(input_file)
    columns = [c for c in table if c.startswith("Rank_")]
    keys = ["DataSet", "op"]
    assert not table.duplicated(keys + ["method"]).any()
    original_methods = sorted(table["method"].unique())
    expected_names = [name for name in original_methods if not (tag.startswith("genetic") and name == "CPA")]
    assert expected_names == names, tag
    complete = (table.groupby(keys)["method"].transform("size") == len(original_methods))
    table = table.loc[complete & table["method"].isin(names)]
    table = table.sort_values(keys + ["method"])
    observed = table["method"].to_numpy().reshape(-1, len(names))
    assert np.all(observed == np.array(names)), tag
    ranks = table[columns].to_numpy().reshape(-1, len(names), len(columns))
    assert np.isfinite(ranks).all(), tag
    precedes = np.less(ranks[:, None, :, :], ranks[:, :, None, :])
    return precedes.sum(axis=0).transpose(2, 0, 1), len(ranks)


def directional_gap(scores):
    return scores[:, None, :] - scores[:, :, None]


def exact_boundaries(binary, context, full_margin, loss, eligible, names):
    g = full_margin.shape[0]
    event_forms = {}
    event_names = {}
    file_lines = []
    for cap in (1, 2):
        for drop in combinations(range(len(names)), cap):
            event_id = len(event_forms)
            keep = [i for i in range(len(names)) if i not in drop]
            active_margin = loss[:, keep][:, :, keep].sum(axis=2)
            after = -directional_gap(active_margin)
            slot = {index: offset for offset, index in enumerate(keep)}
            forms = {}
            for claim, (i, j) in enumerate(eligible):
                if i not in slot or j not in slot:
                    continue
                h = after[:, slot[i], slot[j]]
                if h.max() >= 0:
                    forms[claim] = full_margin[:, i, j], h
            file_lines.append(f"{event_id} {g} {len(forms)}")
            for claim, (f, h) in forms.items():
                integers = " ".join(map(str, [*f, *h]))
                file_lines.append(f"{claim} {integers}")
            event_forms[event_id] = forms
            event_names[event_id] = tuple(names[i] for i in drop)
    result = subprocess.run(
        [str(binary)],
        input="\n".join(file_lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    groups = {}
    for line in result.stdout.splitlines():
        event_id, count, *payload = map(int, line.split())
        assert event_id not in groups
        individual = payload[:count]
        edges = set(zip(payload[count::2], payload[count + 1::2]))
        assert len(payload) == count + 2 * len(edges), (context, event_id)
        assert len(set(individual)) == count, (context, event_id)
        assert all(i < j and i in individual and j in individual for i, j in edges)
        groups[event_names[event_id]] = (individual, edges)
    assert set(groups) == set(event_names.values())
    return groups, len(file_lines) - len(event_forms)


def maximum_independent_size(vertex_count, edges, presolve):
    if not edges:
        return vertex_count, 0
    edge_count = len(edges)
    matrix = coo_array(
        (np.ones(2 * edge_count), (np.repeat(np.arange(edge_count), 2), np.ravel(sorted(edges)))),
        shape=(edge_count, vertex_count),
    ).tocsc()
    # A minimum vertex cover is the complement of a maximum independent set.
    answer = milp(
        c=np.ones(vertex_count),
        integrality=np.ones(vertex_count),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(matrix, 1.0, np.inf),
        options={"mip_rel_gap": 0.0, "presolve": presolve},
    )
    assert answer.status == 0, answer
    cover = np.rint(answer.x).astype(int)
    assert np.max(np.abs(answer.x - cover)) < 1e-6
    assert (matrix @ cover >= 1).all()
    optimum = int(cover.sum())
    assert abs(answer.fun - optimum) < 1e-6
    assert abs(answer.mip_dual_bound - optimum) < 1e-6
    return vertex_count - optimum, answer.mip_node_count


def exact_independence_upper_bound(vertex_count, edges, incumbent):
    neighbors = [0] * vertex_count
    for u, v in edges:
        neighbors[u] |= 1 << v
        neighbors[v] |= 1 << u

    def members(bits):
        while bits:
            bit = bits & -bits
            yield bit.bit_length() - 1
            bits ^= bit

    def color_bound(vertices):
        # Repeated maximal cliques partition the conflict graph.
        bound = 0
        while vertices:
            bound += 1
            clique_choices = vertices
            while clique_choices:
                u = max(members(clique_choices), key=lambda i: (neighbors[i] & clique_choices).bit_count())
                vertices ^= 1 << u
                clique_choices &= neighbors[u]
        return bound

    @lru_cache(maxsize=None)
    def possible(vertices, need):
        if need <= 0:
            return True
        if vertices.bit_count() < need:
            return False
        isolated = sum(1 << i for i in members(vertices) if not (neighbors[i] & vertices))
        if isolated:
            return possible(vertices ^ isolated, need - isolated.bit_count())
        if color_bound(vertices) < need:
            return False
        k = max(members(vertices), key=lambda i: (neighbors[i] & vertices).bit_count())
        others = vertices ^ (1 << k)
        return possible(others & ~neighbors[k], need - 1) or possible(others, need)

    assert not possible((1 << vertex_count) - 1, incumbent + 1), (vertex_count, incumbent)
    return possible.cache_info().currsize


def greedy_size(vertices, edges):
    neighbors = {u: set() for u in vertices}
    for u, v in edges:
        neighbors[u].add(v)
        neighbors[v].add(u)
    left = set(vertices)
    size = 0
    while left:
        choice = min(left, key=lambda u: (len(neighbors[u] & left), u))
        left.difference_update(neighbors[choice] | {choice})
        size += 1
    return size


def check_exclusions(policy, field, names_by_index, risky, conflicts, best):
    excluded = {names_by_index.index(tuple(d)) for d in policy[field]}
    assert len(excluded) == len(policy[field])
    assert excluded <= risky
    assert all(a in excluded or b in excluded for a, b in conflicts)
    assert len(names_by_index) - len(excluded) == best, (field, len(names_by_index) - len(excluded), best)
    return excluded


def audit_configuration(tag, space, tensor, count, names, binary, records, policy, archived, presolve):
    context = (tag, space)
    g = tensor.shape[0]
    basis = np.eye(g, dtype=np.int64)
    if space == "near":
        basis = g * basis + 3
    transformed = np.einsum("ij,jkl->ikl", basis, tensor)
    margins = 4 * directional_gap(transformed.sum(axis=2)) - count * basis.sum(axis=1)[:, None, None]
    eligible = [tuple(pair) for pair in np.argwhere(margins.max(axis=0) >= 0)]
    claim_names = [tuple(names[i] for i in pair) for pair in eligible]
    groups, candidate_cases = exact_boundaries(binary, context, margins, transformed, eligible, names)
    assert set(groups) == set(records), context

    shared, separate = set(), set()
    risky = set()
    release_count, directions_count, pairs_count, simultaneous_count = 0, 0, 0, 0
    originals = set()
    for drop, (directions, conflicts) in groups.items():
        release_count += 1
        directions_count += len(directions)
        simultaneous_count += len(conflicts)
        risky.update(directions)
        common_drop = set(combinations(directions, 2))
        pairs_count += len(common_drop)
        event = records[drop]
        assert event["d"] == len(drop)
        assert {claim_names[x] for x in directions} == {tuple(d) for d in event["directions"]}, (context, drop)
        assert len(directions) == event["individual"], (context, drop)
        assert bool(conflicts) == (event["joint"] >= 2), (context, drop)
        assert bool(directions) == (event["joint"] >= 1), (context, drop)
        shared.update(conflicts)
        if len(drop) == 1:
            originals.update(conflicts)
        separate.update(common_drop)

    direction_index = [claim_names.index(tuple(pair)) for pair in policy["directions"]]
    assert len(direction_index) == len(set(direction_index))
    assert set(direction_index) == risky, context
    assert direction_index == sorted(risky), context
    assert {(direction_index[a], direction_index[b]) for a, b in policy["common_drop_edges"]} == separate, context
    assert len(policy["common_drop_edges"]) == len(separate), context

    example = None
    witnessed = set()
    ids = {name: i for i, name in enumerate(names)}
    for a, b, label, w in policy["shared_edges"]:
        x, y = direction_index[a], direction_index[b]
        drop = tuple(label.split("|"))
        assert x < y and (x, y) not in witnessed, (context, a, b)
        assert (x, y) in groups[drop][1], (context, drop, a, b)
        assert len(w) == g and all(type(t) is int and t >= 0 for t in w) and sum(w) > 0
        witnessed.add((x, y))
        criterion_weights = [sum(int(basis[row, col]) * w[row] for row in range(g)) for col in range(g)]
        if space == "near":
            assert all(4 * g * v >= 3 * sum(criterion_weights) for v in criterion_weights)
        kept = [i for i, name in enumerate(names) if name not in drop]
        for weights, should_pass in ((criterion_weights, True), (w, False)):
            before, after = [], []
            for claim in (x, y):
                i, j = (ids[s] for s in claim_names[claim])
                full = tensor[:, j, :].sum(axis=1) - tensor[:, i, :].sum(axis=1)
                live = tensor[:, j, kept].sum(axis=1) - tensor[:, i, kept].sum(axis=1)
                denominator = count * sum(weights)
                before.append(Fraction(sum(v * int(t) for v, t in zip(weights, full)), denominator))
                after.append(Fraction(sum(v * int(t) for v, t in zip(weights, live)), denominator))
            valid = min(before) >= Fraction(1, 4) and max(after) <= 0
            if should_pass:
                assert valid, (context, a, b)
            if not should_pass and not valid and example is None:
                example = {
                    "tag": tag,
                    "space": space,
                    "drop": drop,
                    "directions": [claim_names[x], claim_names[y]],
                    "generator_coefficients": w,
                    "criterion_weights": criterion_weights,
                    "invalid_direct_gaps_before": list(map(str, before)),
                    "invalid_direct_gaps_after": list(map(str, after)),
                }
    assert witnessed == shared, context

    exact = int(archived["exact"])
    blind = int(archived["ignore_weights"])
    check_exclusions(policy, "exclude", claim_names, risky, shared, exact)
    check_exclusions(policy, "exclude_all_readers", claim_names, risky, separate, blind)
    exact_states = exact_independence_upper_bound(len(eligible), shared, exact)
    blind_states = exact_independence_upper_bound(len(eligible), separate, blind)
    milp_exact, exact_nodes = maximum_independent_size(len(eligible), shared, presolve)
    milp_blind, blind_nodes = maximum_independent_size(len(eligible), separate, presolve)
    if (milp_exact, milp_blind) != (exact, blind):
        print(f"Solver discrepancy {context}: exact {milp_exact}/{exact}, separate {milp_blind}/{blind}", flush=True)
    zero = len(eligible) - len(risky)
    greedy = zero + greedy_size(risky, shared)
    reported = {
        "eligible": len(eligible),
        "zero": zero,
        "ignore_weights": blind,
        "greedy": greedy,
        "exact": exact,
        "edges": len(shared),
        "pairs": len(separate),
    }
    for field, value in reported.items():
        assert value == int(archived[field]), (context, field, value, archived[field])
    diagnostics = {
        "tag": tag,
        "space": space,
        **reported,
        "releases": release_count,
        "screened_individual_feasibility_problems": candidate_cases,
        "individually_feasible_release_directions": directions_count,
        "tested_release_pairs": pairs_count,
        "feasible_release_pairs": simultaneous_count,
        "edges_at_cap_one": len(originals),
        "exact_search_states": exact_states,
        "blind_search_states": blind_states,
        "milp_exact": milp_exact,
        "milp_blind": milp_blind,
        "milp_exact_nodes": exact_nodes,
        "milp_blind_nodes": blind_nodes,
    }
    return diagnostics, example


def parse_args():
    parser = ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--archive", type=Path, help="Use archived_one_correction files from this directory")
    parser.add_argument("--binary", type=Path, default=root / "boundaries")
    parser.add_argument("--output", type=Path, default=root)
    parser.add_argument("--milp-default-presolve", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    results = args.bundle / "results"
    if args.archive is None:
        source = results / "one_correction"
    else:
        source = args.archive / "archived_one_correction"
    with source.with_suffix(".csv").open() as csv_file:
        reports = {(row["tag"], row["space"]): row for row in DictReader(csv_file)}
    policies = {(p["tag"], p["space"]): p for p in json.loads(source.with_suffix(".json").read_text())}
    assert len(reports) == len(policies) == 24
    assert set(reports) == set(policies)
    records = defaultdict(dict)
    for event in json.loads((results / "joint.json").read_text()):
        key = event["tag"], event["space"]
        drop = tuple(event["drop"].split("|"))
        assert drop not in records[key], (key, drop)
        records[key][drop] = event
    assert set(reports) == set(records)
    started = monotonic()
    rows, examples = [], []
    for tag in sorted({tag for tag, _ in reports}):
        info = json.loads((results / f"{tag}.json").read_text())
        count, names = info["summary"]["n"], info["names"]
        assert names == sorted(names) and len(set(names)) == len(names)
        with np.load(results / f"{tag}.npz") as archive:
            tensor = archive["C"]
        if args.inputs is not None:
            prefix, size = tag.rsplit("_", 1)
            rebuilt, rebuilt_count = rebuild_tensor(
                args.inputs / f"{prefix}_performance_top{size}.csv", names, tag
            )
            assert rebuilt_count == count
            np.testing.assert_array_equal(rebuilt, tensor)
        for space in ("near", "simplex"):
            key = tag, space
            row, example = audit_configuration(
                tag, space, tensor, count, names, args.binary.resolve(), records[key], policies[key], reports[key],
                args.milp_default_presolve,
            )
            rows.append(row)
            if example:
                examples.append(example)
            print(f"PASS {tag} {space}: {row['exact']}/{row['eligible']} exact, {row['ignore_weights']} all-readers, "
                  f"{row['tested_release_pairs']} pair checks", flush=True)

    with (args.output / "verified.csv").open("w", newline="") as file:
        writer = DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "witness_misreading.json").write_text(json.dumps(examples, indent=2) + "\n")
    sum_fields = (
        "eligible", "zero", "greedy", "exact", "ignore_weights", "edges", "pairs", "releases",
        "screened_individual_feasibility_problems", "individually_feasible_release_directions",
        "tested_release_pairs", "feasible_release_pairs", "edges_at_cap_one",
    )
    for space in ("near", "simplex"):
        totals = Counter()
        for row in rows:
            if row["space"] == space:
                totals.update({field: row[field] for field in sum_fields})
        print(space, dict(totals))
    print(f"Verified {len(rows)} configurations in {monotonic() - started:.1f} seconds.")


if __name__ == "__main__":
    main()

