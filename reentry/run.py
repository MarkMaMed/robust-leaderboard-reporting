"""Replay each cleaned observed row as a fixed entrant."""
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations
from math import gcd
from pathlib import Path
import csv
import json

import numpy as np

from data import wei
from joint import clip


OUT = Path(__file__).resolve().parent
DOMAINS = ("simplex", "near", "equal")
MARGINS = (4, 10)
POLICIES = ("weak", "strict")
LIMIT = 2


def dot(left, right):
    return sum(x * y for x, y in zip(left, right))


def domain(g, space):
    if space == "equal":
        return np.ones((1, g), dtype=np.int64)
    eye = np.eye(g, dtype=np.int64)
    return eye if space == "simplex" else 3 + g * eye


def basis(size):
    full = (1 << size) - 1
    return [(tuple(int(i == j) for j in range(size)), full ^ (1 << i))
            for i in range(size)]


def narrow(poly, row, bit):
    if all(x >= 0 for x in row):
        if all(x > 0 for x in row):
            return poly
    if max(row) < 0:
        return []
    return clip(poly, row, bit)


def pick(poly, rows):
    """Find one homogeneous integer point with each listed slack positive."""
    if not poly:
        return None
    if not rows:
        return poly[0][0]
    points = []
    for row in rows:
        point = next((point for point, _ in poly if dot(point, row) > 0), None)
        if point is None:
            return None
        points.append(point)
    return tuple(map(sum, zip(*points)))


def digest(ids, edges, pairs):
    data = [sorted(pairs[i] for i in ids), sorted(sorted(pairs[i] for i in ij) for ij in edges)]
    return sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def weight_vector(lambda_num, weights):
    values = [dot(lambda_num, tuple(map(int, col))) for col in weights.T]
    factor = gcd(*values)
    return [x // factor for x in values]


def csv_write(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(table, group):
    sums = {}
    for row in table:
        key = tuple(row[field] for field in group)
        sums.setdefault(key, {"old_rosters": 0, **{col: 0 for col in FIELDS}})
        sums[key]["old_rosters"] += 1
        for col in FIELDS:
            sums[key][col] += row[col]
    return [dict(zip(group, key)) | value for key, value in sorted(sums.items())]


FIELDS = (
    "directed_candidates", "eligible_directions", "eligible_direction_pairs",
    "jointly_eligible_direction_pairs", "updates", "eligible_direction_checks",
    "jointly_eligible_pair_checks", "marginal_losses", "simultaneous_pairs",
    "marginal_update_checks", "simultaneous_update_checks", "rosters_with_loss",
    "rosters_with_pair",
)


def scan_view(tag, ranks, names, criteria, witnesses):
    n, g, count = ranks.shape
    # rank_sums[k, j, i] counts cases with method k strictly ahead of i.
    rank_sums = (ranks[:, :, :, None] < ranks[:, :, None, :]).sum(axis=0).transpose(1, 0, 2)
    full_sums = rank_sums.sum(axis=0)
    all_rosters = []
    all_updates = []
    for entering in range(count):
        pairs = list(permutations((i for i in range(count) if i != entering), 2))
        a, b = np.array(pairs).T
        old = full_sums - rank_sums[entering]
        old_gaps = (old[:, b] - old[:, a]).T
        exits = [None] + [i for i in range(count) if i != entering]
        for space in DOMAINS:
            weights = domain(g, space)
            size = len(weights)
            initial = basis(size)
            old_vertex_gaps = old_gaps @ weights.T
            for denom in MARGINS:
                margin = f"1/{denom}"
                qualifier = denom * old_vertex_gaps - n * weights.sum(axis=1)
                qualified = {int(i): tuple(map(int, qualifier[i]))
                             for i in np.flatnonzero(qualifier.max(axis=1) >= 0)}
                polies = {i: narrow(initial, row, 1 << size) for i, row in qualified.items()}
                old_pair_polies = {}
                for left, right in combinations(qualified, 2):
                    common = narrow(polies[left], qualified[right], 2 << size)
                    if common:
                        old_pair_polies[left, right] = common

                scenario = {"view": tag, "entrant": names[entering], "cases": n,
                            "criteria": g, "old_methods": count - 1, "space": space,
                            "margin": margin}
                by_policy = {policy: [] for policy in POLICIES}
                for leaving in exits:
                    post = full_sums if leaving is None else full_sums - rank_sums[leaving]
                    post_gaps = (post[:, b] - post[:, a]).T
                    adverse = -(post_gaps @ weights.T)
                    live = {i for i in qualified if leaving not in pairs[i]}
                    weak = {}
                    strict = {}
                    row_map = {}
                    for i in sorted(live):
                        row = tuple(map(int, adverse[i]))
                        if max(row) < 0:
                            continue
                        poly = narrow(polies[i], row, 4 << size)
                        if not poly:
                            continue
                        row_map[i] = row
                        weak[i] = pick(poly, ())
                        witness = pick(poly, (row,))
                        if witness is not None:
                            strict[i] = witness

                    weak_edges = {}
                    strict_edges = {}
                    for i, j in combinations(weak, 2):
                        old_poly = old_pair_polies.get((i, j))
                        if old_poly is None:
                            continue
                        both = narrow(narrow(old_poly, row_map[i], 4 << size), row_map[j], 8 << size)
                        if not both:
                            continue
                        weak_edges[i, j] = pick(both, ())
                        if i in strict and j in strict:
                            witness = pick(both, (row_map[i], row_map[j]))
                            if witness is not None:
                                strict_edges[i, j] = witness

                    possible_count = sum(i in live and j in live for i, j in old_pair_polies)
                    for policy, single, edges in (("weak", weak, weak_edges),
                                                  ("strict", strict, strict_edges)):
                        all_updates.append(scenario | {
                            "rule": policy, "exit": "" if leaving is None else names[leaving],
                            "eligible_direction_checks": len(live),
                            "jointly_eligible_pair_checks": possible_count,
                            "marginal_update_checks": len(single),
                            "simultaneous_update_checks": len(edges),
                            "decisions_sha256": digest(single, edges, pairs),
                        })
                        by_policy[policy].append((len(live), possible_count, set(single), set(edges)))
                        for kind, records in (("direction", single), ("pair", edges)):
                            key = (space, margin, policy, "entry_only" if leaving is None else "entry_exit", kind)
                            if records and len(witnesses.setdefault(key, [])) < LIMIT:
                                index, lambda_num = next(iter(records.items()))
                                ids = (index,) if kind == "direction" else index
                                w = weight_vector(lambda_num, weights)
                                witness = scenario | {
                                    "rule": policy,
                                    "exit": None if leaving is None else names[leaving],
                                    "metric_columns": criteria,
                                    "weights_proportional_to": w,
                                    "directions": [],
                                }
                                for i in ids:
                                    old_gap = Fraction(dot(old_gaps[i].tolist(), w), n * sum(w))
                                    post_gap = Fraction(dot(post_gaps[i].tolist(), w), n * sum(w))
                                    assert old_gap >= Fraction(1, denom)
                                    assert post_gap <= 0 and (policy != "strict" or post_gap < 0)
                                    witness["directions"].append({
                                        "a": names[pairs[i][0]], "b": names[pairs[i][1]],
                                        "old_gap": str(old_gap), "post_gap": str(post_gap),
                                    })
                                witnesses[key].append(witness)

                for policy, results in by_policy.items():
                    for cap, selected in (("entry_only", results[:1]), ("entry_up_to_one_exit", results)):
                        direction_union = set().union(*(row[2] for row in selected))
                        pair_union = set().union(*(row[3] for row in selected))
                        all_rosters.append(scenario | {
                            "rule": policy, "update_cap": cap,
                            "directed_candidates": len(pairs), "eligible_directions": len(qualified),
                            "eligible_direction_pairs": len(qualified) * (len(qualified) - 1) // 2,
                            "jointly_eligible_direction_pairs": len(old_pair_polies),
                            "updates": len(selected),
                            "eligible_direction_checks": sum(row[0] for row in selected),
                            "jointly_eligible_pair_checks": sum(row[1] for row in selected),
                            "marginal_losses": len(direction_union), "simultaneous_pairs": len(pair_union),
                            "marginal_update_checks": sum(len(row[2]) for row in selected),
                            "simultaneous_update_checks": sum(len(row[3]) for row in selected),
                            "rosters_with_loss": int(bool(direction_union)),
                            "rosters_with_pair": int(bool(pair_union)),
                            "union_sha256": digest(direction_union, pair_union, pairs),
                        })
    return all_rosters, all_updates


def main():
    rosters, updates, witnesses = [], [], {}
    for tag, ranks, names, criteria, *_ in wei():
        roster, event = scan_view(tag, ranks, names, criteria, witnesses)
        rosters.extend(roster)
        updates.extend(event)
        print(tag, ranks.shape, len(roster), len(event), flush=True)
    group = ("space", "margin", "rule", "update_cap")
    csv_write("totals.csv", summarize(rosters, group))
    csv_write("views.csv", summarize(rosters, ("view",) + group))
    csv_write("rosters.csv", rosters)
    csv_write("updates.csv", updates)
    all_witnesses = [witness for key in sorted(witnesses) for witness in witnesses[key]]
    (OUT / "witnesses.json").write_text(json.dumps(all_witnesses, indent=2) + "\n")
    print("rosters", len(rosters), "updates", len(updates), "witnesses", len(all_witnesses))


if __name__ == "__main__":
    main()
