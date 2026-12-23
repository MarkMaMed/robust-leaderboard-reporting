"""Reproduce the public scFoundry ranking and audit counterfactual withdrawals."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, groupby
from math import lcm
from pathlib import Path

FAMILIES = (
    ("ARI", "NMI", "HOM", "COM", "FMI"),
    ("ASW",),
    ("Acc@kNN", "cLISI", "GC"),
    ("kBET", "BRAS", "CiLISI"),
)
PUBLISHED = (Q(13, 40), Q(1, 10), Q(13, 40), Q(1, 4))
EQUAL = (Q(1, 4),) * 4
SOURCES = {
    "scfoundry_bio_scores.csv": "b73686be65c092549dac6804136d6445ef3c87e4cad7db423d8b89470d6d2781",
    "scfoundry_batch_scores.csv": "2edbd0c53d98d363998ddf363573b20d9f4abe8b513111dfbb04416d5469bba6",
    "scfoundry_results.html": "bf8865ca1479b2e54f78990f8e77cc73450d0acbef74832a26a05791581606e4",
}
METHOD_ALIASES = {
    "PCA (reference)": "PCA",
    "scVI (pretrained Census model)": "scVI",
    "Harmony (baseline)": "Harmony",
    "Seurat RPCA (baseline)": "Seurat RPCA",
    "scVI (de novo) (baseline)": "scVI (de novo)",
    "Seurat CCA (baseline)": "Seurat CCA",
}


def load_scores(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    table = {(row["sample_id"], row["method"]): row for row in rows}
    assert len(table) == len(rows), path
    return table


def read_panels(root):
    for name, digest in SOURCES.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
    bio = load_scores(root / "scfoundry_bio_scores.csv")
    batch = load_scores(root / "scfoundry_batch_scores.csv")
    methods = sorted({method for _, method in bio})
    tissues = sorted({tissue for tissue, _ in bio})
    multi = {tissue for tissue, _ in batch}
    assert len(methods) == 20 and len(tissues) == 26 and len(multi) == 19
    assert bio.keys() == {(t, m) for t in tissues for m in methods}
    assert batch.keys() == {(t, m) for t in multi for m in methods}
    panels = []
    for tissue in tissues:
        for family_index, family in enumerate(FAMILIES):
            if family_index < 3:
                source = bio
            elif tissue in multi:
                source = batch
            else:
                continue
            for metric in family:
                scores = tuple(Q(source[tissue, method][metric]) for method in methods)
                panels.append((tissue in multi, family_index, metric, scores))
    return methods, tissues, multi, panels


def doubled_ranks(scores, survivors):
    """Sort the observed values and assign every tie group its mean position."""
    ranked = {}
    order = sorted(survivors, key=scores.__getitem__, reverse=True)
    first = 1
    for _, group in groupby(order, key=scores.__getitem__):
        tied = list(group)
        doubled_rank = 2 * first + len(tied) - 1
        ranked.update(dict.fromkeys(tied, doubled_rank))
        first += len(tied)
    return ranked


def contribution(score, peer_score, method, peer):
    if score < peer_score:
        return 2
    return int(score == peer_score and method != peer)


def metric_coefficients(panels, weights, tissue_count):
    # Rank values are stored doubled and all four families have complete metric panels when present.
    return tuple(
        weights[family] / (sum(weights if multi else weights[:3]) * len(FAMILIES[family]) * tissue_count * 2)
        for multi, family, _, _ in panels
    )


def all_aggregates(methods, tissues, panels):
    indices = tuple(range(len(methods)))
    weight_choices = (EQUAL, PUBLISHED)
    rational_coeffs = [metric_coefficients(panels, weights, len(tissues)) for weights in weight_choices]
    scale = lcm(*(q.denominator for coeffs in rational_coeffs for q in coeffs))
    coeff_equal, coeff_pub = [tuple(int(q * scale) for q in coeffs) for coeffs in rational_coeffs]
    reference_ranks = [doubled_ranks(scores, indices) for _, _, _, scores in panels]
    contributions = [
        tuple(tuple(contribution(scores[i], scores[k], i, k) for k in indices) for i in indices)
        for _, _, _, scores in panels
    ]
    assert all(ranks[i] == 2 + sum(counts[i]) for ranks, counts in zip(reference_ranks, contributions) for i in indices)
    aggregate_check_count = raw_rank_check_count = 0
    results = {}
    for count in range(3):
        for drops in combinations(indices, count):
            survivors = tuple(i for i in indices if i not in drops)
            eq_sums, pub_sums = {}, {}
            for i in survivors:
                eq_sums[i] = pub_sums[i] = 0
            for (_, _, _, scores), ce, cp, full, counts in zip(
                panels, coeff_equal, coeff_pub, reference_ranks, contributions
            ):
                for i, rank in doubled_ranks(scores, survivors).items():
                    assert rank == full[i] - sum(counts[i][k] for k in drops)
                    raw_rank_check_count += 1
                    eq_sums[i] += ce * rank
                    pub_sums[i] += cp * rank
            # Independently check the aggregate invariant for average ranks under a complete panel.
            for sums in (eq_sums, pub_sums):
                assert 2 * sum(sums.values()) == scale * len(survivors) * (len(survivors) + 1)
                aggregate_check_count += 1
            results[drops] = (eq_sums, pub_sums)
    return results, scale, raw_rank_check_count, aggregate_check_count


def verify_public_table(path, pub, scale, methods):
    html = path.read_text(encoding="utf-8")
    ranking_html = html.split('id="the-ranking"', 1)[1].split('id="how-to-read-these-numbers"', 1)[0]
    table_rows = re.findall(r"<tr[^>]*>(.*?)</tr>", ranking_html, re.S)
    printed = {}
    for row in table_rows:
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)
        if cells:
            method, displayed = (re.sub(r"<[^>]+>", "", cell).strip() for cell in cells[:2])
            printed[METHOD_ALIASES.get(method, method)] = displayed
    assert len(printed) == len(methods) and printed.keys() == set(methods)
    rows = []
    for i in sorted(pub, key=lambda j: (pub[j], methods[j])):
        raw = Q(pub[i], scale)
        rounded_cents = round(100 * raw)
        assert Q(printed[methods[i]]) == Q(rounded_cents, 100)
        rows.append({"method": methods[i], "exact_aggregate_rank": str(raw), "published": printed[methods[i]]})
    return rows


def restrict_nonnegative(low, high, at_equal, at_published):
    """Intersect an interval with a linear function being nonnegative."""
    slope = at_published - at_equal
    if slope == 0:
        return (low, high) if at_equal >= 0 else None
    crossing = Q(-at_equal) / slope
    if slope > 0:
        low = max(low, crossing)
    else:
        high = min(high, crossing)
    return (low, high) if low <= high else None


def lead(aggregates, pair):
    a, b = pair
    return tuple(scores[b] - scores[a] for scores in aggregates)


def at_t(leads, scale, t):
    return Q(leads[0] + t * (leads[1] - leads[0]), scale)


def maximum_overlap(intervals):
    starts = defaultdict(set)
    ends = defaultdict(set)
    for pair, (left, right) in intervals.items():
        starts[left].add(pair)
        ends[right].add(pair)
    active = set()
    best = ()
    witness = None
    for t in sorted(starts.keys() | ends.keys()):
        active.update(starts[t])
        # Both endpoints belong to their intervals.
        if len(active) > len(best):
            best = tuple(sorted(active))
            witness = t
        active.difference_update(ends[t])
    assert not active
    return best, witness


def exact_independent_set(vertices, edges):
    vertices = sorted(vertices)
    lookup = {pair: i for i, pair in enumerate(vertices)}
    neighbors = [0] * len(vertices)
    for left, right in edges:
        u, v = lookup[left], lookup[right]
        neighbors[u] |= 1 << v
        neighbors[v] |= 1 << u

    def bits(mask):
        while mask:
            bit = mask & -mask
            yield bit.bit_length() - 1
            mask ^= bit

    @cache
    def solve(mask):
        if not mask:
            return 0
        start = mask & -mask
        component = 0
        frontier = start
        while frontier:
            component |= frontier
            expanded = 0
            for vertex in bits(frontier):
                expanded |= neighbors[vertex]
            frontier = expanded & mask & ~component
        if component != mask:
            return solve(component) | solve(mask ^ component)
        pivot = max(bits(mask), key=lambda vertex: (neighbors[vertex] & mask).bit_count())
        without = mask ^ (1 << pivot)
        included = (1 << pivot) | solve(without & ~neighbors[pivot])
        excluded = solve(without)
        return max((included, excluded), key=lambda answer: (answer.bit_count(), -answer))

    used = solve((1 << len(vertices)) - 1)
    independent = {vertices[i] for i in bits(used)}
    assert all(not {a, b} <= independent for a, b in edges)
    return independent, solve.cache_info().currsize


def verify_cover_lower_bound(edges, selected_count):
    """Rule out a smaller vertex cover by an independent exact edge-branching check."""

    @cache
    def can_cover(remaining, budget):
        if not remaining:
            return True
        if budget == 0:
            return False
        occupied = set()
        matching_size = 0
        for a, b in remaining:
            if a not in occupied and b not in occupied:
                occupied.update((a, b))
                matching_size += 1
        if matching_size > budget:
            return False
        a, b = remaining[0]
        return any(
            can_cover(tuple(edge for edge in remaining if vertex not in edge), budget - 1)
            for vertex in (a, b)
        )

    if edges:
        assert selected_count > 0
        assert not can_cover(tuple(sorted(edges)), selected_count - 1)
    else:
        assert selected_count == 0
    return can_cover.cache_info().currsize


def audit(aggregates, scale, size, domain, threshold, cap):
    full = aggregates[()]
    cutoff = threshold * scale
    original = {}
    eligible = {}
    for a in range(size):
        for b in range(size):
            if a != b:
                pair = (a, b)
                original[pair] = lead(full, pair)
                interval = restrict_nonnegative(*domain, *(v - cutoff for v in original[pair]))
                if interval is not None:
                    eligible[pair] = interval
    edges = {}
    vulnerable = {}
    i_witness = ((), ())
    j_witness = ((), (), None)
    rows = []
    for drops, scores in aggregates.items():
        if not 0 < len(drops) <= cap:
            continue
        intervals = {}
        for pair, eligible_interval in eligible.items():
            if any(i in drops for i in pair):
                continue
            interval = restrict_nonnegative(*eligible_interval, *(-v for v in lead(scores, pair)))
            if interval is not None:
                intervals[pair] = interval
                vulnerable.setdefault(pair, (drops, interval[0]))
        if len(intervals) > len(i_witness[1]):
            i_witness = (drops, tuple(sorted(intervals)))
        joint, t = maximum_overlap(intervals)
        direct_max = max(
            (sum(left <= candidate <= right for left, right in intervals.values())
             for candidate in {bounds[0] for bounds in intervals.values()}),
            default=0,
        )
        assert len(joint) == direct_max
        if len(joint) > len(j_witness[1]):
            j_witness = (drops, joint, t)
        for a, b in combinations(sorted(intervals), 2):
            left = max(intervals[a][0], intervals[b][0])
            if left <= min(intervals[a][1], intervals[b][1]):
                edges.setdefault((a, b), (drops, left))
        rows.append((drops, intervals, joint, t))
    assert len(j_witness[1]) <= len(i_witness[1]) <= len(vulnerable)
    if domain[0] == domain[1]:
        assert len(i_witness[1]) == len(j_witness[1])
    if j_witness[1]:
        assert all(tuple(sorted((a, b))) in edges for a, b in combinations(j_witness[1], 2))
    independent, states = exact_independent_set(vulnerable, edges)
    cover_states = verify_cover_lower_bound(edges, len(vulnerable) - len(independent))
    safe = eligible.keys() - vulnerable.keys()
    reportable = safe | independent
    for _, intervals, _, _ in rows:
        active, _ = maximum_overlap({pair: interval for pair, interval in intervals.items() if pair in reportable})
        assert len(active) <= 1
    for pair, (drops, t) in vulnerable.items():
        assert not set(drops) & set(pair)
        assert at_t(original[pair], scale, t) >= threshold
        assert at_t(lead(aggregates[drops], pair), scale, t) <= 0
    for pairs, (drops, t) in edges.items():
        for pair in pairs:
            assert not set(drops) & set(pair)
            assert at_t(original[pair], scale, t) >= threshold
            assert at_t(lead(aggregates[drops], pair), scale, t) <= 0
    return eligible, vulnerable, edges, reportable, i_witness, j_witness, states, cover_states, rows


def largest_erased_lead(aggregates, scale, size, domain, cap):
    """Maximize the original lead over all surviving directions with a nonpositive new lead."""
    full = aggregates[()]
    best = None
    for drops, scores in aggregates.items():
        if not 0 < len(drops) <= cap:
            continue
        for a in range(size):
            for b in range(size):
                if a == b or a in drops or b in drops:
                    continue
                pair = (a, b)
                interval = restrict_nonnegative(*domain, *(-v for v in lead(scores, pair)))
                if interval is not None:
                    original = lead(full, pair)
                    for t in set(interval):
                        gap = at_t(original, scale, t)
                        candidate = (gap, pair, drops, t)
                        if best is None or candidate > best:
                            best = candidate
    assert best is not None
    return best


def report_audit(name, methods, aggregates, scale, domain, threshold, cap, largest_erasure, retain_all_rows):
    eligible, vulnerable, edges, reportable, i_witness, j_witness, states, cover_states, rows = audit(
        aggregates, scale, len(methods), domain, threshold, cap
    )

    def names(sequences):
        return [methods[i] for i in sequences]

    def comparison(pair, drops, t):
        weights = tuple(a + t * (b - a) for a, b in zip(EQUAL, PUBLISHED))
        return {
            "direction": names(pair),
            "withdraw": names(drops),
            "t": str(t),
            "weights": list(map(str, weights)),
            "original_lead": str(at_t(lead(aggregates[()], pair), scale, t)),
            "survivor_lead": str(at_t(lead(aggregates[drops], pair), scale, t)),
        }

    gap, pair, drops, t = largest_erasure
    assert bool(vulnerable) == (gap >= threshold)
    result = {
        "policy": name,
        "cap": cap,
        "threshold_mean_rank": str(threshold),
        "threshold_full_rank_range_fraction": str(threshold / (len(methods) - 1)),
        "eligible": len(eligible),
        "U": len(vulnerable),
        "I": len(i_witness[1]),
        "J": len(j_witness[1]),
        "safe": len(eligible) - len(vulnerable),
        "conflict_edges": len(edges),
        "max_list_at_most_one_loss": len(reportable),
        "withdrawal_scenarios": len(rows),
        "independent_set_search_states": states,
        "independent_cover_check_states": cover_states,
        "largest_erased_lead_over_all_directions": comparison(pair, drops, t),
        "I_witness": {
            "withdraw": names(i_witness[0]),
            "directions": list(map(names, i_witness[1])),
        },
        "J_witness": [comparison(pair, j_witness[0], j_witness[2]) for pair in j_witness[1]],
        "vulnerable_witnesses": [
            comparison(pair, drops, t) for pair, (drops, t) in sorted(vulnerable.items())
        ],
        "graph_edge_witnesses": [
            [comparison(pair, drops, t) for pair in pairs] for pairs, (drops, t) in sorted(edges.items())
        ],
        "reported_directions": list(map(names, sorted(reportable))),
    }
    if retain_all_rows:
        result["all_failure_intervals"] = [
            {
                "withdraw": names(drops),
                "intervals": [
                    {"direction": names(pair), "t_closed_interval": list(map(str, interval))}
                    for pair, interval in sorted(intervals.items())
                ],
                "max_joint_count": len(joint),
                "witness_t": None if t is None else str(t),
            }
            for drops, intervals, joint, t in rows
        ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    methods, tissues, multi, panels = read_panels(args.input_dir)
    aggregates, scale, raw_checks, agg_checks = all_aggregates(methods, tissues, panels)
    publication = verify_public_table(args.input_dir / "scfoundry_results.html", aggregates[()][1], scale, methods)
    reference = {
        "source_sha256": SOURCES,
        "method_count": len(methods),
        "tissue_count": len(tissues),
        "multi_batch_tissue_count": len(multi),
        "scored_metric_panels": len(panels),
        "tied_metric_panels": sum(len(set(scores)) < len(scores) for _, _, _, scores in panels),
        "raw_rerank_checks": raw_checks,
        "aggregate_invariants": agg_checks,
        "published_scores_verified": publication,
        "equal_weights": list(map(str, EQUAL)),
        "published_weights": list(map(str, PUBLISHED)),
    }
    assert EQUAL[-1] == PUBLISHED[-1]
    domains = {"published": (Q(1), Q(1)), "equal": (Q(0), Q(0)), "equal_to_published": (Q(0), Q(1))}
    assert len(methods) == 20
    thresholds = (Q(1, 4), Q(19, 400), Q(19, 200), Q(19, 100), Q(19, 50), Q(19, 20), Q(19, 4))
    erasures = {
        (name, cap): largest_erased_lead(aggregates, scale, len(methods), domain, cap)
        for name, domain in domains.items()
        for cap in (1, 2)
    }
    reports = [
        report_audit(
            name, methods, aggregates, scale, domain, threshold, cap, erasures[name, cap],
            retain_all_rows=threshold == Q(1, 4)
        )
        for threshold in thresholds
        for cap in ((1, 2) if threshold == Q(1, 4) else (2,))
        for name, domain in domains.items()
    ]
    output = {"input_and_raw_checks": reference, "audits": reports}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    columns = (
        "policy", "cap", "threshold_mean_rank", "threshold_full_rank_range_fraction", "eligible",
        "U", "I", "J", "safe", "conflict_edges", "max_list_at_most_one_loss",
    )
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(columns)
    for report in reports:
        writer.writerow(report[column] for column in columns)


if __name__ == "__main__":
    main()
