"""Certify weak-loss nonedges inside the two sets of published selected lists."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from csv import DictReader, DictWriter
from gzip import open as gzip_open
from itertools import combinations, permutations
from json import load
from math import lcm
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import linprog


TAGS = tuple(
    f"{family}_{size}"
    for family in (
        "cellular_iid", "cellular_ood", "chemical_combo",
        "chemical_single", "genetic_combo", "genetic_single",
    )
    for size in (100, 5000)
)
DOMAINS = ("simplex", "near")
POLICIES = ("addition", "both")


def raw_ranks(path, tag):
    """Recover the case-by-criterion weak orders from the public ranking CSV."""
    cases = defaultdict(dict)
    methods = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = DictReader(stream)
        criteria = [name for name in reader.fieldnames if name.startswith("Rank_")]
        if not criteria:
            raise ValueError(f"{tag}: no ranking criteria")
        for row in reader:
            key = row["DataSet"], row["op"]
            method = row["method"]
            if method in cases[key]:
                raise ValueError(f"{tag}: duplicate case and method {key}, {method}")
            ranks = tuple(int(row[name]) for name in criteria)
            if min(ranks) < 1:
                raise ValueError(f"{tag}: invalid rank {ranks}")
            cases[key][method] = ranks
            methods.add(method)

    # Clean the public views as specified before recomputing any ranks.
    complete = [case for case in cases.values() if case.keys() == methods]
    if tag.startswith("genetic"):
        methods.remove("CPA")
    names = sorted(methods)
    ranks = np.asarray(
        [[case[method] for method in names] for case in complete], dtype=np.int64
    ).transpose(0, 2, 1)
    return ranks, names, len(cases) - len(complete)


def rerank(ranks):
    """For each roster, sum competition ranks over the surviving cases."""
    methods = ranks.shape[2]
    result = []
    for leave in range(-1, methods):
        roster = [j for j in range(methods) if j != leave]
        # The withdrawn row's own rank is unused; every live rank has this formula.
        total = 1 + (ranks[..., None] > ranks[:, :, None, roster]).sum(axis=-1)
        result.append(total.sum(axis=0))
    return np.asarray(result)


def transform(values, domain):
    """Represent the coefficient row in coordinates on the ordinary simplex."""
    if domain == "simplex":
        return values
    criteria = values.shape[-1]
    return criteria * values + 3 * values.sum(axis=-1, keepdims=True)


def singleton_possible(qualifies, loss, names, pairs):
    """Check one claim, using exact axes and two-axis threshold boundaries."""
    # loss is the nonnegative target (minus the post-release rank lead).
    possible = ((qualifies >= 0)[None, :, :] & (loss >= 0)).any(axis=-1)
    for j in range(qualifies.shape[-1]):
        for k in range(qualifies.shape[-1]):
            qp, qn = qualifies[:, j], qualifies[:, k]
            crossing = (qp > 0) & (qn < 0)
            value = loss[:, :, k] * qp - loss[:, :, j] * qn
            possible |= crossing[None, :] & (value >= 0)
    for index, (a, b) in enumerate(pairs):
        possible[a + 1, index] = False
        possible[b + 1, index] = False
    if possible.shape != (len(names) + 1, len(pairs)):
        raise RuntimeError("Unexpected roster-screen shape")
    return possible


def minimum_effect_sum(ranks, p, q):
    """Minimize the sum of both entrants' effects over one cut in each cell."""
    a, b = p
    c, d = q
    endpoints = ranks[:, :, [a, b, c, d]]
    # Smaller printed rank is better. At a tied insertion threshold, an
    # incumbent gains one worse rank only if it strictly follows the entrant.
    # Cutting before every endpoint has the same (zero) gap effects as
    # cutting after all of them, which the highest threshold represents.
    beats = endpoints[..., None] < endpoints[:, :, None, :]
    x = beats[..., 1].astype(np.int8) - beats[..., 0]
    y = beats[..., 3].astype(np.int8) - beats[..., 2]
    return (x + y).min(axis=-1).sum(axis=0)


def separation(rows):
    """Find an integer combination of the rows strictly negative on every axis."""
    # Solve a tiny scaled dual problem only to propose a separating mixture.
    # A solver status or floating violation never certifies a nonedge.
    scales = np.maximum(np.abs(rows).max(axis=1), 1)
    normal = rows / scales[:, None]
    row_count, criteria = rows.shape
    objective = [0] * row_count + [-1]
    result = linprog(
        objective,
        A_ub=np.column_stack((normal.T, np.ones(criteria))),
        b_ub=np.zeros(criteria),
        A_eq=[[1] * row_count + [0]],
        b_eq=[1],
        bounds=[(0, None)] * row_count + [(None, None)],
        method="highs",
    )
    if not result.success or not np.isfinite(result.x).all():
        return False
    ratios = [
        max(0.0, float(v / scale)).as_integer_ratio()
        for v, scale in zip(result.x, scales)
    ]
    den = lcm(*(b for _, b in ratios))
    multipliers = [a * (den // b) for a, b in ratios]
    return all(
        sum(y * int(coefficient) for y, coefficient in zip(multipliers, col)) < 0
        for col in rows.T
    )


FIELDS = (
    "tag", "domain", "policy", "cases", "incomplete_cases", "criteria", "incumbents",
    "list_size", "certified_pairs", "release_contexts", "single_loss_exclusions",
    "integer_separations",
)


def verify_view(record, tag, domain, ranks, names, incomplete, totals):
    n, g, m = ranks.shape
    if (record["tag"], record["space"], record["names"]) != (tag, domain, names):
        raise ValueError(f"{tag}, {domain}: saved view identity does not match the raw CSV")
    candidates = list(permutations(range(m), 2))
    a, b = np.asarray(candidates).T
    gaps = (totals[:, :, b] - totals[:, :, a]).transpose(0, 2, 1)
    first = transform(4 * gaps[0] - n, domain)
    eligible = first.max(axis=1) >= 0
    pairs = [pair for pair, allowed in zip(candidates, eligible) if allowed]
    if [list(pair) for pair in pairs] != record["pairs"]:
        raise ValueError(f"{tag}, {domain}: independently reconstructed eligibility disagrees")
    effect = -(ranks[:, :, a] > ranks[:, :, b]).sum(axis=0).T
    gaps = gaps[:, eligible, :]
    best = gaps + effect[None, eligible, :]
    first = first[eligible]
    loss = transform(-best, domain)
    # Each two-axis check adds at most two products of these coefficients.
    maximum_coeff = max(int(np.abs(first).max()), int(np.abs(loss).max()))
    if 2 * maximum_coeff**2 > np.iinfo(np.int64).max:
        raise ValueError("Input coefficient range exceeds the integer singleton screen")
    single = singleton_possible(first, loss, names, pairs)

    for policy in POLICIES:
        started = monotonic()
        chosen = record["results"][policy]["chosen"]
        size = record["results"][policy]["one"]
        if len(chosen) != size or len(set(chosen)) != size:
            raise ValueError(f"{tag}, {domain}, {policy}: invalid selected list")
        if not all(type(i) is int and 0 <= i < len(pairs) for i in chosen):
            raise ValueError(f"{tag}, {domain}, {policy}: invalid direction indices")
        stats = Counter()
        for p, q in combinations(chosen, 2):
            p_ends, q_ends = pairs[p], pairs[q]
            endpoints = set(p_ends + q_ends)
            # A worst-case shared entrant may come last everywhere. Thus this
            # check also covers releases with no entrant, including exits alone.
            rosters = [0]
            if policy == "both":
                rosters.extend(i + 1 for i in range(m) if i not in endpoints)
            shared_minimum = None
            for roster in rosters:
                stats["release_contexts"] += 1
                if not (single[roster, p] and single[roster, q]):
                    stats["single_loss_exclusions"] += 1
                    continue
                if shared_minimum is None:
                    shared_minimum = minimum_effect_sum(ranks, p_ends, q_ends)
                # Every jointly losing scenario must pass five weak inequalities:
                # two original leads, two independent best post-release leads,
                # and the smallest sum of the two post-release leads at one cut.
                summed_loss = transform(
                    -gaps[roster, p] - gaps[roster, q] - shared_minimum, domain
                )
                rows = np.asarray((
                    first[p], first[q], loss[roster, p], loss[roster, q], summed_loss,
                ))
                if not separation(rows):
                    raise ValueError(
                        f"{tag}, {domain}, {policy}: no integer separation for selected "
                        f"pair {(p, q)} and withdrawal {roster - 1}"
                    )
                stats["integer_separations"] += 1
            stats["certified_pairs"] += 1
        if stats["certified_pairs"] != size * (size - 1) // 2:
            raise RuntimeError("Incomplete pair enumeration")
        if stats["single_loss_exclusions"] + stats["integer_separations"] != stats["release_contexts"]:
            raise RuntimeError("Incomplete release enumeration")
        print(
            tag, domain, policy, size, dict(stats), f"{monotonic() - started:.2f} s",
            flush=True,
        )
        yield dict(
            tag=tag, domain=domain, policy=policy, cases=n, incomplete_cases=incomplete,
            criteria=g, incumbents=m, list_size=size,
            **{field: stats[field] for field in FIELDS[8:]},
        )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Raw public rankings directory")
    parser.add_argument("--records", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--tags", nargs="+", choices=TAGS, default=TAGS)
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=DOMAINS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.tags)) != len(args.tags) or len(set(args.domains)) != len(args.domains):
        parser.error("Each requested tag and domain must appear once")
    results = []
    for tag in args.tags:
        base, size = tag.rsplit("_", 1)
        raw = args.inputs / f"{base}_performance_top{size}.csv"
        ranks, names, incomplete = raw_ranks(raw, tag)
        totals = rerank(ranks)
        for domain in args.domains:
            saved = args.records / f"{tag}.{domain}.json.gz"
            with gzip_open(saved, "rt", encoding="utf-8") as stream:
                record = load(stream)
            results.extend(verify_view(record, tag, domain, ranks, names, incomplete, totals))
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
