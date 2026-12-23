"""Rebuild the cap-two full-simplex single-correction graphs and certify their optima."""
from argparse import ArgumentParser
from collections import defaultdict
from csv import DictReader, DictWriter
from fractions import Fraction
from gzip import GzipFile
from itertools import combinations, permutations
import json
from math import gcd
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np


TAUS = ("0.25", "0.26", "0.30", "0.50")
RULES = ("ties_fail", "strict_reversal")
BASE = "0.25", RULES[0]


def load_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path, key):
    with path.open(newline="") as stream:
        rows = [row for row in DictReader(stream) if row.get("space", "simplex") == "simplex"]
    return {tuple(row[k] for k in key): row for row in rows}


def gap_form(scores, a, b):
    return tuple(int(value) for value in scores[:, b] - scores[:, a])


def dot(weights, form):
    return sum(w * coefficient for w, coefficient in zip(weights, form))


def weighted_leads(weights, count, before, after):
    assert len(weights) == len(before) == len(after)
    assert all(type(w) is int and w >= 0 for w in weights) and sum(weights) > 0
    denominator = count * sum(weights)
    return Fraction(dot(weights, before), denominator), Fraction(dot(weights, after), denominator)


def check_failure(weights, count, before, after, tau, strict):
    lead, survivor = weighted_leads(weights, count, before, after)
    assert lead >= tau and (survivor < 0 if strict else survivor <= 0), (lead, survivor, tau, strict)
    return list(map(str, (lead, survivor)))


def boundary_groups(binary, dimension, releases):
    lines = []
    for event_id, (_, _, forms) in enumerate(releases):
        lines.append(f"{event_id} {dimension} {len(forms)}")
        for label, (f, h) in forms.items():
            lines.append(f"{label} " + " ".join(map(str, f + h)))
    result = subprocess.run([binary], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
    groups = []
    for line in result.stdout.splitlines():
        event_id, individual, *payload = map(int, line.split())
        offset = 2 * individual
        assert event_id == len(groups) and len(payload) >= offset and (len(payload) - offset) % 3 == 0
        statuses = dict(zip(payload[:offset:2], payload[1:offset:2]))
        pairs = {(a, b): status for a, b, status in zip(payload[offset::3], payload[offset+1::3], payload[offset+2::3])}
        assert len(statuses) == individual and len(pairs) == (len(payload) - offset) // 3
        assert set(statuses) <= releases[event_id][2].keys()
        assert all(status in (1, 3) for status in statuses.values())
        assert all(a < b and status in (1, 3) and status <= min(statuses[a], statuses[b])
                   for (a, b), status in pairs.items())
        groups.append((statuses, pairs))
    assert len(groups) == len(releases)
    return groups


def check_boundary_cases(binary):
    margin = (1, 1)
    cases = [
        ("tie-only direction", (), {0: ((1, -1), (-1, 1))}),
        ("strict via averaging", (), {0: (margin, (1, 0)), 1: (margin, (0, 1))}),
        ("strict alone, tie-only together", (), {0: (margin, (1, -1)), 1: (margin, (-1, 1))}),
        ("incompatible", (), {0: (margin, (1, -2)), 1: (margin, (-2, 1))}),
    ]
    assert boundary_groups(binary, 2, cases) == [
        ({0: 1}, {}), ({0: 3, 1: 3}, {(0, 1): 3}),
        ({0: 3, 1: 3}, {(0, 1): 1}), ({0: 3, 1: 3}, {}),
    ]


def clip_claim(polytope, forms, first_bit, clip):
    f, h = forms
    return clip(clip(polytope, f, first_bit), h, first_bit << 1)


def find_witness(polytope, survivor_forms, strict):
    assert polytope
    if not strict:
        return polytope[0][0]
    rays = [next(ray for ray, _ in polytope if dot(ray, form) > 0)
            for form in survivor_forms]
    weights = tuple(map(sum, zip(*rays)))
    divisor = gcd(*weights)
    return tuple(w // divisor for w in weights)


def maximum_list(eligible, edges, maxind, upper_bound, greedy_size, use_archive_search):
    vertex_order = sorted({j for pair in edges for j in pair})
    isolated = eligible - set(vertex_order)
    if not edges:
        return isolated, len(isolated), 0, 1
    index = {p: i for i, p in enumerate(vertex_order)}
    indexed = sorted((index[a], index[b]) for a, b in edges)
    if use_archive_search:
        pick, greedy, nodes = maxind(len(vertex_order), indexed)
    else:
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_array

        n, edge_count = len(vertex_order), len(indexed)
        incidence = coo_array(
            (np.ones(2 * edge_count), (np.repeat(np.arange(edge_count), 2), np.ravel(indexed))),
            shape=(edge_count, n),
        ).tocsc()
        result = milp(
            c=np.ones(n), integrality=np.ones(n), bounds=Bounds(0.0, 1.0),
            constraints=LinearConstraint(incidence, 1.0, np.inf),
            options={"mip_rel_gap": 0.0, "presolve": False},
        )
        assert result.status == 0, result
        cover = np.rint(result.x).astype(int)
        assert np.max(np.abs(result.x - cover)) < 1e-6 and (incidence @ cover >= 1).all()
        pick = np.flatnonzero(cover == 0)
        greedy = greedy_size(range(n), indexed)
        nodes = result.mip_node_count
    chosen = {vertex_order[i] for i in pick} | isolated
    assert len(chosen) == len(pick) + len(isolated)
    assert all(a not in chosen or b not in chosen for a, b in edges)
    states = upper_bound(len(vertex_order), indexed, len(pick))
    return chosen, len(isolated) + greedy, nodes, states


def archive_list(policy, eligible, label_id, key):
    omissions = [label_id[tuple(claim)] for claim in policy[key]]
    assert len(set(omissions)) == len(omissions) and set(omissions) <= eligible
    return eligible - set(omissions)


def compare_baseline(archive, report, config, label_id, check):
    risky = {label_id[tuple(label)] for label in archive["directions"]}
    assert config["risky"] == risky
    common_reader = set()
    for a, b, drop, weights in archive["shared_edges"]:
        pair = tuple(label_id[tuple(archive["directions"][i])] for i in (a, b))
        assert pair in config["by_drop"][drop][1] and pair not in common_reader
        for claim in pair:
            check(drop, claim, weights)
        common_reader.add(pair)
    assert common_reader == config["shared"].keys()
    all_readers = {
        tuple(label_id[tuple(archive["directions"][i])] for i in (a, b))
        for a, b in archive["common_drop_edges"]
    }
    assert all_readers == config["all_readers"].keys()
    for list_key, graph_key, report_key in (
        ("exclude", "shared", "exact"), ("exclude_all_readers", "all_readers", "ignore_weights")
    ):
        fixed = archive_list(archive, config["eligible"], label_id, list_key)
        assert len(fixed) == len(config[graph_key + "_list"]) == int(report[report_key])
        assert all(a not in fixed or b not in fixed for a, b in config[graph_key])
    assert len(config["eligible"]) == int(report["eligible"])
    assert len(config["eligible"] - risky) == int(report["zero"])
    assert len(common_reader) == int(report["edges"]) and len(all_readers) == int(report["pairs"])


def process_view(bundle, tag, binary, inputs, baseline_policy, baseline_report, baseline_events,
                 margin_view_rows, maxind, upper_bound, greedy_size, rebuild_tensor, clip):
    results = bundle / "results"
    info = load_json(results / f"{tag}.json")
    names, count = info["names"], info["summary"]["n"]
    assert names == sorted(set(names))
    with np.load(results / f"{tag}.npz") as archive:
        tensor = archive["C"]
    if inputs is not None:
        prefix, size = tag.rsplit("_", 1)
        rebuilt, rebuilt_count = rebuild_tensor(inputs / f"{prefix}_performance_top{size}.csv", names, tag)
        assert rebuilt_count == count
        np.testing.assert_array_equal(rebuilt, tensor)
    dimension, model_count, _ = tensor.shape
    model_ids = tuple(range(model_count))
    claim_indices = tuple(permutations(model_ids, 2))
    claim_labels = tuple((names[a], names[b]) for a, b in claim_indices)
    label_id = {claim: i for i, claim in enumerate(claim_labels)}
    full = tensor.sum(axis=2)
    originals = [gap_form(full, a, b) for a, b in claim_indices]
    simplex = [(tuple(int(i == j) for j in range(dimension)), ((1 << dimension) - 1) ^ (1 << i))
               for i in range(dimension)]
    first_bit = 1 << dimension
    raw_releases = []
    live_by_drop = {}
    for cap in (1, 2):
        for removed in combinations(model_ids, cap):
            survivors = set(model_ids) - set(removed)
            drop = "|".join(names[i] for i in removed)
            live = tensor[:, :, sorted(survivors)].sum(axis=2)
            dropset = {j: gap_form(live, b, a) for j, (a, b) in enumerate(claim_indices)
                       if a in survivors and b in survivors}
            raw_releases.append((drop, removed, dropset))
            live_by_drop[drop] = dropset
    assert live_by_drop.keys() == baseline_events.keys()
    margin_rows = load_json(bundle / "margins" / f"{tag}_witnesses.json")
    margin_records = {(r["tau"], r["rule"], r["drop"]): r for r in margin_rows}
    assert len(margin_rows) == len(margin_records) == len(raw_releases) * len(TAUS) * len(RULES)
    configs = {}
    optimum_cache = {}

    def check(drop, claim, weights, tau, strict):
        return check_failure(weights, count, originals[claim],
                             tuple(-v for v in live_by_drop[drop][claim]), tau, strict)

    for tau_label in TAUS:
        tau = Fraction(tau_label)
        full_forms = [tuple(tau.denominator * gap - tau.numerator * count for gap in form)
                      for form in originals]
        eligible = {j for j, f in enumerate(full_forms) if max(f) >= 0}
        releases = [(drop, removed, {j: (full_forms[j], h) for j, h in raw.items()
                                    if j in eligible and max(h) >= 0})
                    for drop, removed, raw in raw_releases]
        boundary = boundary_groups(binary, dimension, releases)
        for strict, rule in enumerate(RULES):
            tau_rule = tau_label, rule
            by_drop = {}
            shared, all_readers = {}, {}
            risky = set()
            shared_count = 0
            all_readers_count = 0
            largest_margin_joint = 0

            for (drop, removed, forms), (individual, common) in zip(releases, boundary):
                candidates = [j for j, status in individual.items() if not strict or status == 3]
                pairs = {pair for pair, status in common.items() if not strict or status == 3}
                common_drop = set(combinations(candidates, 2))
                assert pairs <= common_drop
                by_drop[drop] = set(candidates), pairs
                risky.update(candidates)
                shared_count += len(pairs)
                all_readers_count += len(common_drop)

                reference = margin_records[tau_label, rule, drop]
                assert reference["tag"] == tag and reference["d"] == len(removed)
                assert reference["drop_mask"] == sum(1 << i for i in removed)
                assert set(candidates) == {label_id[tuple(label)] for label in reference["directions"]}
                assert len(candidates) == reference["individual"]
                assert bool(pairs) == (reference["joint"] >= 2)
                assert bool(candidates) == (reference["joint"] >= 1)
                largest_margin_joint = max(largest_margin_joint, reference["joint"])
                weights = reference["weights"]
                assert len(weights) == dimension and all(type(w) is int and w >= 0 for w in weights) and sum(weights) > 0
                broken = set()
                for j, (f, h) in forms.items():
                    after = dot(weights, h)
                    if dot(weights, f) >= 0 and (after > 0 if strict else after >= 0):
                        broken.add(j)
                        label = "|".join(claim_labels[j])
                        assert check(drop, j, weights, tau, strict) == reference["before_after_leads"][label]
                assert broken == {label_id[tuple(label)] for label in reference["broken"]}
                assert len(broken) == reference["joint"] == len(reference["before_after_leads"])
                if tau_rule == BASE:
                    original = baseline_events[drop]
                    assert set(candidates) == {label_id[tuple(label)] for label in original["directions"]}
                    assert len(candidates) == original["individual"] and reference["joint"] == original["joint"]

                polytope_by_claim = {}
                proof_by_claim = {}

                def claim_polytope(j):
                    if j not in polytope_by_claim:
                        polytope_by_claim[j] = clip_claim(simplex, forms[j], first_bit, clip)
                    return polytope_by_claim[j]

                def individual_proof(j):
                    if j not in proof_by_claim:
                        witness = find_witness(claim_polytope(j), [forms[j][1]], strict)
                        proof_by_claim[j] = (witness, check(drop, j, witness, tau, strict))
                    return proof_by_claim[j]

                for a, b in sorted(pairs - shared.keys()):
                    polytope = clip_claim(claim_polytope(a), forms[b], first_bit << 2, clip)
                    witness = find_witness(polytope, [forms[a][1], forms[b][1]], strict)
                    shared[a, b] = (drop, witness, [check(drop, j, witness, tau, strict) for j in (a, b)])
                for a, b in sorted(common_drop - all_readers.keys()):
                    all_readers[a, b] = (drop, individual_proof(a), individual_proof(b))
            assert shared.keys() <= all_readers.keys()
            assert risky <= eligible
            assert len(eligible) == int(margin_view_rows[tag, tau_label, rule]["eligible"])
            assert len(risky) == int(margin_view_rows[tag, tau_label, rule]["u_without_anchors"])
            assert largest_margin_joint == int(margin_view_rows[tag, tau_label, rule]["j_without_anchors"])
            def optimize(edges):
                key = frozenset(eligible), frozenset(edges)
                if key not in optimum_cache:
                    optimum_cache[key] = maximum_list(
                        eligible, edges, maxind, upper_bound, greedy_size, tau_rule == BASE
                    )
                return optimum_cache[key]

            shared_list, shared_greedy, shared_nodes, shared_states = optimize(shared)
            distinct_list, distinct_greedy, distinct_nodes, distinct_states = optimize(all_readers)
            assert len(distinct_list) <= len(shared_list)
            print(f"CHECK {tag} {tau_label} {rule}: {len(shared_list)} / {len(distinct_list)}", flush=True)
            configs[tau_rule] = dict(
                eligible=eligible, risky=risky, shared=shared, all_readers=all_readers, by_drop=by_drop,
                shared_list=shared_list, all_readers_list=distinct_list, release_shared_pairs=shared_count,
                release_all_readers_pairs=all_readers_count, shared_greedy=shared_greedy,
                all_readers_greedy=distinct_greedy, shared_search_nodes=shared_nodes, all_readers_search_nodes=distinct_nodes,
                shared_upper_bound_states=shared_states, all_readers_upper_bound_states=distinct_states,
            )

    compare_baseline(baseline_policy, baseline_report, configs[BASE], label_id,
                     lambda d, c, w: check(d, c, w, Fraction(1, 4), False))
    return summarize(tag, claim_labels, label_id, configs, baseline_policy)


def compare_config(config, reference):
    assert config["by_drop"].keys() == reference["by_drop"].keys()
    for key in ("eligible", "risky", "shared", "all_readers"):
        assert set(config[key]) <= set(reference[key])
    removed_individual, removed_shared, removed_distinct = 0, 0, 0
    for drop, (individual, shared) in config["by_drop"].items():
        old_individual, old_shared = reference["by_drop"][drop]
        assert individual <= old_individual and shared <= old_shared
        removed_individual += len(old_individual) - len(individual)
        removed_shared += len(old_shared) - len(shared)
        removed_distinct += len(old_individual) * (len(old_individual) - 1) // 2
        removed_distinct -= len(individual) * (len(individual) - 1) // 2
    return dict(
        eligible_removed=len(reference["eligible"]) - len(config["eligible"]),
        risky_removed=len(reference["risky"]) - len(config["risky"]),
        shared_edges_removed=len(reference["shared"]) - len(config["shared"]),
        all_readers_edges_removed=len(reference["all_readers"]) - len(config["all_readers"]),
        release_feasible_directions_removed=removed_individual, release_shared_pairs_removed=removed_shared,
        release_all_readers_pairs_removed=removed_distinct,
        shared_optimum_change=len(config["shared_list"]) - len(reference["shared_list"]),
        all_readers_optimum_change=len(config["all_readers_list"]) - len(reference["all_readers_list"]),
    )


def fixed_stats(fixed, config):
    exposures = [len(fixed & directions) for directions, _ in config["by_drop"].values()]
    shared_conflicts = [sum(a in fixed and b in fixed for a, b in edges)
                        for _, edges in config["by_drop"].values()]
    assert not any(shared_conflicts)
    return dict(
        original_size=len(fixed),
        still_eligible=len(fixed & config["eligible"]),
        globally_ineligible=len(fixed - config["eligible"]),
        risky=len(fixed & config["risky"]),
        worst_common_reader_failures=int(max(exposures) > 0),
        worst_all_readers_failures=max(exposures),
        releases_with_possible_failure=sum(value > 0 for value in exposures),
        releases_with_multiple_readers_failures=sum(value > 1 for value in exposures),
        shared_edges_inside_list=sum(a in fixed and b in fixed for a, b in config["shared"]),
        all_readers_edges_inside_list=sum(a in fixed and b in fixed for a, b in config["all_readers"]),
    )


def summarize(tag, claim_labels, label_id, configs, baseline_policy):
    baseline = configs[BASE]
    fixed_lists = {
        "shared": archive_list(baseline_policy, baseline["eligible"], label_id, "exclude"),
        "all_readers": archive_list(baseline_policy, baseline["eligible"], label_id, "exclude_all_readers"),
    }
    rows, differences, frozen, proof = [], [], [], []
    for (tau, rule), config in configs.items():
        context = dict(tag=tag, tau=tau, rule=rule)
        rows.append(dict(
            **context, releases=len(config["by_drop"]),
            eligible=len(config["eligible"]), zero=len(config["eligible"] - config["risky"]),
            risky=len(config["risky"]), shared_max=len(config["shared_list"]),
            all_readers_max=len(config["all_readers_list"]), shared_edges=len(config["shared"]),
            all_readers_edges=len(config["all_readers"]),
            release_individually_feasible=sum(len(values[0]) for values in config["by_drop"].values()),
            **{k: v for k, v in config.items() if isinstance(v, int)},
        ))
        differences.append(dict(**context, reference="0.25 ties_fail", **compare_config(config, baseline)))
        if rule == RULES[1]:
            differences.append(dict(**context, reference="same tau ties_fail",
                                    **compare_config(config, configs[tau, RULES[0]])))
        for kind, fixed in fixed_lists.items():
            row = fixed_stats(fixed, config)
            if kind == "all_readers":
                assert row["all_readers_edges_inside_list"] == 0 and row["worst_all_readers_failures"] <= 1
            frozen.append(dict(**context, archived_list=kind, **row))

        proof.append(dict(
            **context, eligible=sorted(config["eligible"]), risky=sorted(config["risky"]),
            shared_list=sorted(config["shared_list"]), all_readers_list=sorted(config["all_readers_list"]),
            shared_edges=[[a, b, *value] for (a, b), value in sorted(config["shared"].items())],
            all_readers_edges=[[a, b, *value] for (a, b), value in sorted(config["all_readers"].items())],
            releases={drop: [sorted(individual), sorted(shared)]
                      for drop, (individual, shared) in config["by_drop"].items()},
        ))
    return rows, differences, frozen, dict(tag=tag, claims=claim_labels, configurations=proof)


def aggregate(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    result = []
    for group, entries in groups.items():
        result.append(dict(
            **dict(zip(keys, group)), views=len(entries),
            **{key: sum(row[key] for row in entries) for key, value in entries[0].items()
               if isinstance(value, int) and not key.startswith("worst_")},
            **{key: max(row[key] for row in entries) for key, value in entries[0].items()
               if isinstance(value, int) and key.startswith("worst_")},
        ))
    assert all(row["views"] == 12 for row in result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    sys.path[:0] = [str(bundle / "src"), str(bundle / "list_verifier")]
    from one_correction import maxind
    from verify import exact_independence_upper_bound, greedy_size, rebuild_tensor
    from joint import clip

    check_boundary_cases(args.binary.resolve())
    baseline_results = bundle / "results"
    baseline = load_csv(baseline_results / "one_correction.csv", ("tag",))
    policies = {p["tag"]: p for p in load_json(baseline_results / "one_correction.json") if p["space"] == "simplex"}
    baseline_events = defaultdict(dict)
    for event in load_json(baseline_results / "joint.json"):
        if event["space"] == "simplex":
            assert event["drop"] not in baseline_events[event["tag"]]
            baseline_events[event["tag"]][event["drop"]] = event
    assert len(baseline) == len(policies) == len(baseline_events) == 12
    assert sum(map(len, baseline_events.values())) == 972
    margin = load_csv(bundle / "margins" / "views.csv", ("tag", "tau", "rule"))
    assert len(margin) == 12 * len(TAUS) * len(RULES)

    started = monotonic()
    rows, differences, frozen, proof = [], [], [], []
    for tag in sorted(policies):
        view, view_differences, view_frozen, view_proof = process_view(
            bundle, tag, args.binary.resolve(), args.inputs, policies[tag], baseline[tag,], baseline_events[tag],
            margin, maxind, exact_independence_upper_bound, greedy_size, rebuild_tensor, clip
        )
        rows.extend(view)
        differences.extend(view_differences)
        frozen.extend(view_frozen)
        proof.append(view_proof)
        by_tau = "  ".join(f"{r['tau']}/{r['rule']}: {r['shared_max']}/{r['all_readers_max']}" for r in view)
        print(f"PASS {tag} ({monotonic() - started:.1f}s) {by_tau}", flush=True)
    totals = aggregate(rows, ("tau", "rule"))
    base = totals[0]
    assert (base["eligible"], base["zero"], base["shared_max"], base["all_readers_max"]) == (1380, 569, 927, 687)
    assert base["releases"] == 972
    for name, values in (
        ("views", rows), ("totals", totals), ("differences", differences),
        ("differences_totals", aggregate(differences, ("tau", "rule", "reference"))),
        ("frozen", frozen), ("frozen_totals", aggregate(frozen, ("tau", "rule", "archived_list"))),
    ):
        write_csv(args.output / f"{name}.csv", values)
    with (args.output / "graph_certificates.json.gz").open("wb") as target:
        with GzipFile(fileobj=target, mode="wb", filename="", mtime=0) as compressed:
            compressed.write((json.dumps(proof, separators=(",", ":")) + "\n").encode())
    print(f"Verified {len(rows)} configurations and {sum(r['releases'] for r in rows)} release-policy cases "
          f"in {monotonic() - started:.1f}s.", flush=True)


if __name__ == "__main__":
    main()

