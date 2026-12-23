"""Exact scPerturBench cap-two margin and reversal sensitivity."""
import csv
import json
from fractions import Fraction
from itertools import combinations, permutations
from math import gcd
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from core import matrix
from data import wei
from joint import clip


OUT = Path("margins")
MARGINS = tuple(map(Fraction, ("0.25", "0.26", "0.30", "0.50")))
TAUS = ("0.25", "0.26", "0.30", "0.50")
RULES = ("ties_fail", "strict_reversal")
CONFIGS = tuple((label, tau, rule) for label, tau in zip(TAUS, MARGINS) for rule in RULES)


def primitive(weights):
    divisor = gcd(*weights)
    return tuple(weight // divisor for weight in weights)


def dot(vector, form):
    return sum(x * y for x, y in zip(vector, form))


def independently_feasible(f, h, strict):
    """Check the axes and the cut edges of the full-lead halfspace."""
    if any(x >= 0 and (y > 0 if strict else y >= 0) for x, y in zip(f, h)):
        return True
    for i, j in permutations(range(len(f)), 2):
        if f[i] > 0 > f[j]:
            after = f[i] * h[j] - f[j] * h[i]
            after_fails = after > 0 if strict else after >= 0
            if after_fails:
                return True
    return False


def extend(polytope, forms, first_bit, previously_strict, strict):
    f, h = forms
    next_polytope = clip(polytope, f, first_bit)
    if not next_polytope:
        return []
    next_polytope = clip(next_polytope, h, first_bit << 1)
    if strict and next_polytope:
        # For every required strict inequality, a vertex must make it positive.
        # The vertex active masks give this condition without tolerances.
        required = previously_strict | (first_bit << 1)
        for _, active in next_polytope:
            required &= active
        if required:
            return []
    return next_polytope


def maximize(forms, dimension, strict):
    simplex = [
        (tuple(int(i == j) for j in range(dimension)), ((1 << dimension) - 1) ^ (1 << i))
        for i in range(dimension)
    ]
    first_bit = 1 << dimension
    prefiltered = []
    for direction, inequalities in forms.items():
        f, h = inequalities
        if max(f) < 0 or (max(h) <= 0 if strict else max(h) < 0):
            continue
        intersection = extend(simplex, inequalities, first_bit, 0, strict)
        if intersection:
            prefiltered.append((direction, len(intersection)))
    expected = {
        direction for direction, (f, h) in forms.items()
        if max(f) >= 0 and (max(h) > 0 if strict else max(h) >= 0)
        and independently_feasible(f, h, strict)
    }
    assert {direction for direction, _ in prefiltered} == expected

    candidates = [direction for direction, _ in sorted(prefiltered, key=lambda item: item[1])]
    best = ()
    best_polytope = simplex
    nodes = 0

    def search(polytope, remaining, included, strict_mask):
        nonlocal best, best_polytope, nodes
        nodes += 1
        level = len(included)
        if level > len(best):
            best, best_polytope = included, polytope
        if level + len(remaining) <= len(best):
            return
        bit = first_bit << (2 * level)
        feasible = []
        for direction in remaining:
            intersection = extend(polytope, forms[direction], bit, strict_mask, strict)
            if intersection:
                feasible.append((direction, intersection))
        feasible.sort(key=lambda item: len(item[1]))
        for offset, (direction, intersection) in enumerate(feasible):
            if level + len(feasible) - offset <= len(best):
                break
            search(
                intersection,
                [other for other, _ in feasible[offset + 1:]],
                included + (direction,),
                strict_mask | (bit << 1),
            )

    search(simplex, candidates, (), 0)
    if strict and best:
        # This sum normalizes to a convex average with positive coefficients.
        # Select one vertex with strictly positive h for every included direction.
        vertices = [next(v for v, _ in best_polytope if dot(v, forms[p][1]) > 0) for p in best]
        witness = primitive(tuple(map(sum, zip(*vertices))))
    else:
        witness = best_polytope[0][0]
    return sorted(expected), sorted(best), witness, nodes


def rank_totals(ranks):
    # Reconstruct competition ranks from the input order independently of core.matrix.
    return rankdata(ranks, method="min", axis=-1).sum(axis=0, dtype=np.int64)


def mask(indices):
    return sum(1 << index for index in indices)


def labels(names, indices):
    return "|".join(names[i] for i in indices)


def direction_labels(names, directions):
    return [[names[a], names[b]] for a, b in directions]


def evaluate_view(tag, ranks, names, baseline):
    n, dimension, model_count = ranks.shape
    counts = matrix(ranks)
    full = counts.sum(axis=2)
    full_verify = rank_totals(ranks)
    assert np.array_equal(full + n, full_verify)
    drops = [departures for size in (1, 2) for departures in combinations(range(model_count), size)]
    results = {(label, rule): [] for label, _, rule in CONFIGS }
    for departures in drops:
        survivors = tuple(i for i in range(model_count) if i not in departures)
        live = counts[:, :, survivors].sum(axis=2)
        live_verify = rank_totals(ranks[:, :, survivors])
        assert np.array_equal(live[:, survivors] + n, live_verify)
        direct = {
            (a, b): (tuple(map(int, full[:, b] - full[:, a])), tuple(map(int, live[:, a] - live[:, b])))
            for a, b in permutations(survivors, 2)
        }
        raw_drops = labels(names, departures)
        previous = {}
        for label, tau, rule in CONFIGS:
            strict = rule == "strict_reversal"
            forms = {
                direction: (tuple(tau.denominator * value - tau.numerator * n for value in raw), lost)
                for direction, (raw, lost) in direct.items()
            }
            directions, broken, witness, nodes = maximize(forms, dimension, strict)
            assert len(witness) == dimension and min(witness) >= 0 and sum(witness) > 0
            full_score = [dot(witness, map(int, values)) for values in full_verify.T]
            live_score = dict(zip(survivors, (dot(witness, map(int, values)) for values in live_verify.T)))
            den = n * sum(witness)
            checked = []
            gaps = {}
            for a, b in direct:
                before = full_score[b] - full_score[a]
                after = live_score[b] - live_score[a]
                after_fails = after < 0 if strict else after <= 0
                if before * tau.denominator >= tau.numerator * den and after_fails:
                    checked.append((a, b))
                    gaps[f"{names[a]}|{names[b]}"] = [str(Fraction(before, den)), str(Fraction(after, den))]
            assert sorted(checked) == broken, (tag, departures, label, rule, broken, witness, checked)
            assert set(broken).issubset(directions)
            item = dict(
                tau=label, rule=rule, tag=tag, d=len(departures), drop=raw_drops,
                drop_mask=mask(departures), individual=len(directions), joint=len(broken),
                directions=direction_labels(names, directions),
                weights=witness, broken=direction_labels(names, broken),
                before_after_leads=gaps, nodes=nodes,
            )
            index = (label, rule)
            results[index].append(item)
            if label == "0.25" and rule == "ties_fail":
                reference = baseline[(tag, raw_drops)]
                assert len(directions) == reference["individual"] and len(broken) == reference["joint"], item
                assert sorted(item["directions"]) == sorted(reference["directions"]), item
            if strict:
                closed = results[(label, "ties_fail")][-1]
                assert len(broken) <= closed["joint"]
                assert set(map(tuple, item["directions"])).issubset(map(tuple, closed["directions"]))
            if rule in previous:
                assert len(broken) <= previous[rule]["joint"]
                assert set(map(tuple, item["directions"])).issubset(map(tuple, previous[rule]["directions"]))
            previous[rule] = item
    return full, results


def summarize_view(tag, names, n, full, label, tau, rule, scenarios, original, bounded):
    all_directions = sorted({tuple(pair) for item in scenarios for pair in item["directions"]})
    pair_bits = {pair: 1 << i for i, pair in enumerate(all_directions)}
    removal = [
        (item["drop_mask"], sum(pair_bits[tuple(pair)] for pair in item["directions"]), item["joint"])
        for item in scenarios
    ]
    anchor_masks = sorted(mask(anchors) for anchors in combinations(range(len(names)), len(names) // 2))
    anchor_harms = []
    for anchor in anchor_masks:
        union = 0
        joint = 0
        for drop, direction_bits, depth in removal:
            if not anchor & drop:
                union |= direction_bits
                joint = max(joint, depth)
        anchor_harms.append((anchor, union.bit_count(), joint))
    u_opt = min(u for _, u, _ in anchor_harms)
    j_opt = min(j for _, _, j in anchor_harms)
    best_u = [row for row in anchor_harms if row[1] == u_opt]
    best_j = [row for row in anchor_harms if row[2] == j_opt]
    u_selection = best_u[0]
    j_selection = best_j[0]
    u_lex = min(best_u, key=lambda row: (row[2], row[0]))
    j_lex = min(best_j, key=lambda row: (row[1], row[0]))
    j_max_at_u_opt = max(row[2] for row in best_u)
    u_max_at_j_opt = max(row[1] for row in best_j)
    eligible = sum(
        int(tau.denominator * int(max(full[:, b] - full[:, a])) >= tau.numerator * n)
        for a, b in permutations(range(len(names)), 2)
    )

    result = dict(
        tau=label, rule=rule, tag=tag, m=len(names), budget=len(names) // 2, eligible=eligible,
        u_without_anchors=len(all_directions),
        i_without_anchors=max(item["individual"] for item in scenarios),
        j_without_anchors=max(item["joint"] for item in scenarios),
        u_opt=u_opt, j_opt=j_opt, num_u_opt=len(best_u), num_j_opt=len(best_j),
        num_both_opt=sum(row[2] == j_opt for row in best_u), masks_at_budget=len(anchor_masks),
        j_at_u_opt_selected=u_selection[2], j_at_u_opt_min=u_lex[2], j_at_u_opt_max=j_max_at_u_opt,
        u_at_j_opt_selected=j_selection[1], u_at_j_opt_min=j_lex[1], u_at_j_opt_max=u_max_at_j_opt,
        min_joint_gain_vs_u_opt=u_lex[2] - j_opt,
        max_joint_gain_vs_u_opt=j_max_at_u_opt - j_opt,
        min_certificate_cost=j_lex[1] - u_opt,
        max_certificate_cost=u_max_at_j_opt - u_opt,
        certificates_u_opt=eligible - u_opt,
        certificates_j_opt_best=eligible - j_lex[1],
        certificates_j_opt_worst=eligible - u_max_at_j_opt,
    )
    for policy, row in (
        ("u_opt", u_selection), ("u_then_j_opt", u_lex), ("j_opt", j_selection), ("j_then_u_opt", j_lex),
        ("u_opt_highest_j", next(row for row in best_u if row[2] == j_max_at_u_opt)),
        ("j_opt_highest_u", next(row for row in best_j if row[1] == u_max_at_j_opt)),
    ):
        anchor, _, harm = row
        result[f"{policy}_anchors"] = labels(names, (i for i in range(len(names)) if anchor & (1 << i)))
        witness = next(item for item in scenarios if not anchor & item["drop_mask"] and item["joint"] == harm)
        result[f"{policy}_j_witness_drop"] = witness["drop"]
        result[f"{policy}_j_witness_weights"] = "|".join(map(str, witness["weights"]))

    if label == "0.25" and rule == "ties_fail":
        name_index = dict(zip(names, range(len(names))))
        def harm_at(anchors):
            anchor_mask = mask(name_index[name] for name in anchors.split("|"))
            return next(j for anchor, _, j in anchor_harms if anchor == anchor_mask)
        assert result["u_opt_anchors"] == bounded["exact_anchors"]
        assert eligible == int(bounded["eligible"])
        assert eligible - u_opt == int(bounded["exact"])
        assert len(all_directions) == int(bounded["vulnerable_unanchored"])
        reproduced = dict(
            any=result["u_without_anchors"], shared_roster=result["i_without_anchors"],
            shared_both=result["j_without_anchors"], joint_opt=j_opt, top=harm_at(bounded["top_anchors"]),
            greedy=harm_at(bounded["greedy_anchors"]), selected=u_selection[2], best_tie=u_lex[2],
            worst_tie=j_max_at_u_opt, loss=result["min_certificate_cost"], num_joint_opt=len(best_j),
        )
        assert all(value == int(original[key]) for key, value in reproduced.items()), (tag, reproduced, original)
        mean_depth = Fraction(sum(row[2] for row in anchor_harms), len(anchor_harms))
        assert float(mean_depth) == float(original["mean"])
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_baseline(path, size_field):
    with Path(path).open(newline="") as stream:
        return {
            row["tag"]: row for row in csv.DictReader(stream)
            if row["space"] == "simplex" and row[size_field] == "2"
        }


def main():
    baseline = {
        (row["tag"], row["drop"]): row
        for row in json.loads(Path("results/joint.json").read_text())
        if row["space"] == "simplex"
    }
    original = read_baseline("results/shared.csv", "d")
    bounded = read_baseline("bounded/views.csv", "cap")
    views = []
    scenario_count = 0
    for tag, ranks, names, *rest in wei():
        full, results = evaluate_view(tag, ranks, names, baseline)
        view_rows = [
            summarize_view(tag, names, len(ranks), full, label, tau, rule, results[(label, rule)],
                           original[tag], bounded[tag])
            for label, tau, rule in CONFIGS
        ]
        views.extend(view_rows)
        scenario_count += len(results[("0.25", "ties_fail")])
        records = [item for rows in results.values() for item in rows]
        (OUT / f"{tag}_witnesses.json").write_text(json.dumps(records, separators=(",", ":")) + "\n")
        write_csv(OUT / "views.csv", views)
        print(f"{tag}: verified {len(records)} exact cases; per-view CSV updated", flush=True)

    assert scenario_count == len(baseline) == 972
    assert len(views) == 96 and len(original) == len(bounded) == 12
    totals = []
    sum_fields = [key for key, value in views[0].items() if isinstance(value, int)]
    for label, tau, rule in CONFIGS:
        rows = [row for row in views if (row["tau"], row["rule"]) == (label, rule)]
        totals.append(dict(
            tau=label, rule=rule, views=len(rows),
            **{key: sum(row[key] for row in rows) for key in sum_fields},
            views_with_disjoint_optima=sum(row["num_both_opt"] == 0 for row in rows),
        ))
    base = totals[0]
    expected = dict(
        eligible=1380, u_without_anchors=811, i_without_anchors=244, j_without_anchors=67,
        j_opt=32, j_at_u_opt_selected=51, j_at_u_opt_min=51, j_at_u_opt_max=52,
        min_certificate_cost=35, certificates_u_opt=1034, certificates_j_opt_best=999,
    )
    assert all(base[key] == value for key, value in expected.items()), base
    write_csv(OUT / "totals.csv", totals)
    for row in totals:
        print(
            row["tau"], row["rule"], "U*", row["u_opt"], "J*", row["j_opt"],
            "J @ U*", (row["j_at_u_opt_min"], row["j_at_u_opt_max"]),
            "U @ J*", (row["u_at_j_opt_min"], row["u_at_j_opt_max"]),
            "certificate cost", (row["min_certificate_cost"], row["max_certificate_cost"]),
            flush=True,
        )


if __name__ == "__main__":
    main()

