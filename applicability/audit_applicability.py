#!/usr/bin/env python3
"""Audit concrete applicability of the stored no-anchor rank-reporting lists."""

import argparse
import csv
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc


POLICIES = ("all_eligible", "zero_loss", "common_weight", "different_readers")
SCENARIOS = ("no_withdrawal", "most_absent", "fewest_valid", "most_sign_losses")


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def departure_sets(size):
    return [()] + list(combinations(range(size), 1)) + list(combinations(range(size), 2))


def load_view(results, item, summary):
    tag, space = item["tag"], item["space"]
    metadata = json.loads((results / f"{tag}.json").read_text())
    with np.load(results / f"{tag}.npz") as data:
        counts = data["C"]
    criteria, size, _ = counts.shape
    names = metadata["names"]
    cases = metadata["summary"]["n"]
    pairs = np.array(list(permutations(range(size), 2)))
    named_pairs = [tuple(names[index] for index in pair) for pair in pairs]
    left, right = pairs.T
    contributions = counts[:, right, :] - counts[:, left, :]
    full = contributions.sum(axis=2)
    vertices = np.eye(criteria, dtype=np.int64)
    if space == "near":
        vertices = criteria * vertices + 3
    eligible = (4 * (vertices @ full) >= cases * vertices.sum(axis=1, keepdims=True)).any(axis=0)
    reversible = set(map(tuple, item["directions"]))
    excluded_common = set(map(tuple, item["exclude"]))
    excluded_readers = set(map(tuple, item["exclude_all_readers"]))
    assert excluded_common <= reversible and excluded_readers <= reversible
    assert reversible <= {pair for pair, qualifies in zip(named_pairs, eligible) if qualifies}
    policies = np.array([
        eligible,
        eligible & np.array([pair not in reversible for pair in named_pairs]),
        eligible & np.array([pair not in excluded_common for pair in named_pairs]),
        eligible & np.array([pair not in excluded_readers for pair in named_pairs]),
    ])
    assert policies.sum(axis=1).tolist() == [
        int(summary[key]) for key in ("eligible", "zero", "exact", "ignore_weights")
    ]
    common = [tuple(pair) not in excluded_common for pair in item["directions"]]
    readers = [tuple(pair) not in excluded_readers for pair in item["directions"]]
    assert all(not (common[i] and common[j]) for i, j, *_ in item["shared_edges"])
    assert all(not (readers[i] and readers[j]) for i, j in item["common_drop_edges"])
    return metadata, pairs, contributions, policies, vertices


def sampled_weights(criteria, space, power, seed):
    # Sorted uniform spacings have the uniform Dirichlet law on the simplex.
    # Round the breaks to the dyadic grid before differencing. Every sign
    # comparison below uses the resulting exact homogeneous integer weights.
    base = 1 << 24
    points = qmc.Sobol(criteria - 1, scramble=True, seed=seed).random_base2(power)
    breaks = np.sort(np.rint(points * base).astype(np.int64), axis=1)
    weights = np.diff(breaks, axis=1, prepend=0, append=base)
    if space == "near":
        weights = criteria * weights + 3 * base
    return weights


def evaluate(weights, cases, pairs, contributions, policies, departures):
    full = contributions.sum(axis=2)
    eligible_now = 4 * (weights @ full) >= cases * weights.sum(axis=1, keepdims=True)
    assert np.all(~eligible_now | policies[0])
    assert np.all(eligible_now.sum(axis=1) <= len(pairs) // 2)
    membership = policies.T.astype(np.int64)
    active = eligible_now @ membership
    shape = (len(SCENARIOS), len(weights), len(POLICIES))
    absent = np.zeros(shape, dtype=np.int64)
    ties = np.zeros(shape, dtype=np.int64)
    reversals = np.zeros(shape, dtype=np.int64)
    witness = np.zeros(shape, dtype=np.int64)
    any_tie = np.zeros_like(eligible_now)
    any_reversal = np.zeros_like(eligible_now)
    for index, drop in enumerate(departures[1:], start=1):
        endpoints_remain = ~np.isin(pairs, drop).any(axis=1)
        missing = eligible_now[:, ~endpoints_remain] @ membership[~endpoints_remain]
        live_contributions = full[:, endpoints_remain] - contributions[:, endpoints_remain][:, :, drop].sum(axis=2)
        live_gap = weights @ live_contributions
        live_active = eligible_now[:, endpoints_remain]
        tied = live_active & (live_gap == 0)
        reversed_ = live_active & (live_gap < 0)
        any_tie[:, endpoints_remain] |= tied
        any_reversal[:, endpoints_remain] |= reversed_
        tied_counts = tied @ membership[endpoints_remain]
        reversed_counts = reversed_ @ membership[endpoints_remain]
        losses = tied_counts + reversed_counts
        assert not losses[:, 1].any()
        assert (losses[:, 2:] <= 1).all()
        improve = (
            missing > absent[1],
            missing + losses > absent[2] + ties[2] + reversals[2],
            losses > ties[3] + reversals[3],
        )
        for scenario, update in enumerate(improve, start=1):
            absent[scenario][update] = missing[update]
            ties[scenario][update] = tied_counts[update]
            reversals[scenario][update] = reversed_counts[update]
            witness[scenario][update] = index
    valid = active - absent - ties - reversals
    assert (valid >= 0).all()
    counts = dict(weight_qualified=eligible_now.sum(axis=1), active=active,
                  absent=absent, ties=ties, reversals=reversals, valid=valid)
    directions = dict(active=eligible_now.sum(axis=0), tied=any_tie.sum(axis=0),
                      reversed=any_reversal.sum(axis=0),
                      failed=(any_tie | any_reversal).sum(axis=0))
    return counts, witness, directions


def ratios(directed, eligible, listed, qualified, active, absent, ties, reversals, valid):
    def ratio(numerator, denominator):
        return numerator / denominator if denominator else ""

    return dict(
        eligible_share_of_directed=ratio(eligible, directed),
        list_share_of_eligible=ratio(listed, eligible),
        inapplicable_share_of_list=ratio(listed - active, listed),
        absent_share_of_active=ratio(absent, active),
        sign_loss_share_of_active=ratio(ties + reversals, active),
        sign_loss_share_of_present=ratio(ties + reversals, active - absent),
        reversal_share_of_present=ratio(reversals, active - absent),
        valid_share_of_active=ratio(valid, active),
        valid_share_of_weight_qualified=ratio(valid, qualified),
        valid_share_of_directed=ratio(valid, directed),
    )


def fixed_rows(tag, item, metadata, policies, weights, counts, witness, departures):
    names = metadata["names"]
    criteria = metadata["criteria"]
    directed = policies.shape[1]
    listed = policies.sum(axis=1)
    labels = ["equal", *[f"vertex:{criterion}" for criterion in criteria]]
    for weight_index, label in enumerate(labels):
        for policy, policy_label in enumerate(POLICIES):
            for scenario, scenario_label in enumerate(SCENARIOS):
                record = {key: int(value[scenario, weight_index, policy])
                          for key, value in counts.items() if value.ndim == 3}
                active = int(counts["active"][weight_index, policy])
                qualified = int(counts["weight_qualified"][weight_index])
                drop = departures[witness[scenario, weight_index, policy]]
                yield dict(tag=tag, space=item["space"], policy=policy_label, selector=scenario_label,
                           weight=label, weight_vector="|".join(map(str, weights[weight_index])),
                           criteria="|".join(criteria), drop="|".join(names[i] for i in drop),
                           directed=directed, eligible=int(listed[0]), listed=int(listed[policy]),
                           weight_qualified=qualified, active=active,
                           inapplicable=int(listed[policy] - active), **record,
                           **ratios(directed, int(listed[0]), int(listed[policy]), qualified, active, **record))


def sample_aggregates(tag, space, listed, directed, counts):
    draws = len(counts["weight_qualified"])
    for policy, policy_label in enumerate(POLICIES):
        active = counts["active"][:, policy]
        for scenario, scenario_label in enumerate(SCENARIOS):
            chosen = {key: value[scenario, :, policy] for key, value in counts.items() if value.ndim == 3}
            descriptions = {}
            for key, vector in dict(active=active, **chosen).items():
                low, median, high = np.quantile(vector, [0.05, 0.5, 0.95], method="inverted_cdf")
                descriptions.update({f"{key}_{label}": number for label, number in
                                     zip(("min", "p05", "median", "p95", "max"),
                                         (int(vector.min()), int(low), int(median), int(high), int(vector.max())))})
            pooled = {key: int(value.sum()) for key, value in chosen.items()}
            yield dict(tag=tag, space=space, policy=policy_label, selector=scenario_label,
                       draws=draws, directed=directed, eligible=int(listed[0]), listed=int(listed[policy]),
                       weight_qualified=counts["weight_qualified"].mean(), active=active.mean(),
                       inapplicable=listed[policy] - active.mean(),
                       **{key: value.mean() for key, value in chosen.items()}, **descriptions,
                       **ratios(directed * draws, int(listed[0]) * draws, int(listed[policy]) * draws,
                                int(counts["weight_qualified"].sum()), int(active.sum()), **pooled))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-power", type=int, default=14)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.results / "one_correction.csv").open(newline="") as file:
        summaries = {(row["tag"], row["space"]): row for row in csv.DictReader(file)}
    items = json.loads((args.results / "one_correction.json").read_text())
    assert len(items) == len(summaries) == 24
    fixed, sampled, direction_rows = [], [], []
    totals = {}
    tags = sorted({item["tag"] for item in items})
    for item in items:
        tag, space = item["tag"], item["space"]
        metadata, pairs, contributions, policies, vertices = load_view(args.results, item, summaries[tag, space])
        cases = metadata["summary"]["n"]
        names = metadata["names"]
        assert len(metadata["criteria"]) == len(vertices)
        departures = departure_sets(len(names))
        weights = np.concatenate([np.ones((1, len(vertices)), dtype=np.int64), vertices])
        counts, witness, _ = evaluate(weights, cases, pairs, contributions, policies, departures)
        fixed.extend(fixed_rows(tag, item, metadata, policies, weights, counts, witness, departures))
        weights = sampled_weights(len(vertices), space, args.sample_power, 1967 + tags.index(tag))
        counts, _, directions = evaluate(weights, cases, pairs, contributions, policies, departures)
        listed = policies.sum(axis=1)
        sampled.extend(sample_aggregates(tag, space, listed, len(pairs), counts))
        if space not in totals:
            totals[space] = [listed.copy(), len(pairs), {key: value.copy() for key, value in counts.items()}]
        else:
            totals[space][0] += listed
            totals[space][1] += len(pairs)
            for key, value in counts.items():
                totals[space][2][key] += value
        for index, (first, second) in enumerate(pairs):
            direction_rows.append(dict(tag=tag, space=space, first=names[first], second=names[second],
                                       **{policy: int(policies[j, index]) for j, policy in enumerate(POLICIES)},
                                       draws=len(weights), **{key: int(value[index]) for key, value in directions.items()}))
        print(tag, space, listed.tolist(), flush=True)
    for space, (listed, directed, counts) in totals.items():
        sampled.extend(sample_aggregates("sum_of_views", space, listed, directed, counts))
    write_csv(args.output / "fixed_weights.csv", fixed)
    write_csv(args.output / "sampled_weights.csv", sampled)
    write_csv(args.output / "direction_applicability.csv", direction_rows)


if __name__ == "__main__":
    main()

