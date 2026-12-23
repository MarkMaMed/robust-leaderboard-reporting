"""Independent exact exclusion certificate for shared fractional-only conflicts."""
from argparse import ArgumentParser
from fractions import Fraction
from itertools import combinations, product
import json
from math import ceil, floor, lcm
from pathlib import Path

import numpy as np

from sweep import MARGINS, read_json
from verify_graph import cut_forms, dot, excluded, raw_ranks, rerank


Q = Fraction


def active_vertices(forms):
    """Enumerate vertices by solving every independent set of active boundaries."""
    g = len(forms[0])
    axes = np.eye(g, dtype=int).tolist()
    vertices = set()
    for active in combinations(forms + axes, g - 1):
        matrix = [[Q(c) for c in row] + [Q(0)] for row in active] + [[Q(1)] * (g + 1)]
        for j in range(g):
            pivot = next((i for i in range(j, g) if matrix[i][j]), None)
            if pivot is None:
                break
            matrix[j], matrix[pivot] = matrix[pivot], matrix[j]
            z = matrix[j][j]
            matrix[j] = [v / z for v in matrix[j]]
            for i in range(g):
                if i != j and matrix[i][j]:
                    z = matrix[i][j]
                    matrix[i] = [a - z * b for a, b in zip(matrix[i], matrix[j])]
        else:
            weights = tuple(row[-1] for row in matrix)
            if min(weights) >= 0 and all(dot(weights, row) >= 0 for row in forms):
                vertices.add(weights)
    return sorted(vertices)


def integer_grid_certificate(polygon, x, y, cap):
    # A small-denominator reference lets us check attainable integer sums
    # near the narrow continuous interval. All bounds use exact arithmetic.
    reference = tuple(w.limit_denominator(10) for w in polygon[0])
    assert sum(reference) == 1 and min(reference) >= 0
    scale = lcm(*(w.denominator for w in reference))
    units = [int(w * scale) for w in reference]
    lower, upper = [], []
    for weight in polygon:
        delta = [w - r for w, r in zip(weight, reference)]
        lower.append(dot(weight, y) - sum(max(0, z) * c for z, c in zip(delta, cap)))
        upper.append(-dot(weight, x) - sum(min(0, z) * c for z, c in zip(delta, cap)))
    lo, hi = min(lower), max(upper)
    # For each fixed integer cut vector and each feasible weight, w_ref*k
    # must lie in [lo, hi]. Bounds follow by taking extrema at vertices and
    # then allowing any k in its box to bound the reference-weight error.
    first_max, last_max = ceil(scale * lo), floor(scale * hi)
    positive = [j for j, w in enumerate(reference) if w > 0]
    ranges = [range(min(int(cap[j]), max(0, last_max) // units[j]) + 1) for j in positive]
    count, min_lead = 0, None
    for values in product(*ranges):
        z = sum(units[j] * v for j, v in zip(positive, values))
        if not first_max <= z <= last_max:
            continue
        count += 1
        choice = [0] * len(cap)
        for j, v in zip(positive, values):
            choice[j] = v
        # Other k values can only increase the first post-entry lead.
        bound = min(dot(w, [a + b for a, b in zip(x, choice)]) for w in polygon)
        assert bound > 0, ("integer lattice certificate failed", choice, bound)
        min_lead = bound if min_lead is None else min(bound, min_lead)
    return dict(
        reference=list(map(str, reference)), lower=str(lo), upper=str(hi), scale=scale,
        allowed_reference_numerators=list(range(first_max, last_max + 1)),
        checked_partial_integer_vectors=count, minimum_first_post_entry_gap_sum=str(min_lead),
        vertices=[list(map(str, weight)) for weight in polygon],
    )


def confirm_exception(data, inputs, p, q, level, witness):
    tag, pairs = data["tag"], data["pairs"]
    family, size = tag.rsplit("_", 1)
    ranks, names, _ = raw_ranks(inputs / f"{family}_performance_top{size}.csv", tag)
    assert names == data["names"]
    n, _, m = ranks.shape
    a, b = np.asarray([pairs[p], pairs[q]]).T
    totals = rerank(ranks)
    gaps = totals[:, :, b] - totals[:, :, a]
    margin = MARGINS[level]
    qualify = (margin.denominator * gaps[0] - margin.numerator * n).T
    cuts = cut_forms(ranks, pairs[p], pairs[q])
    start_x, start_y = (cuts[j].sum(axis=0) for j in (2, 3))
    cap = cuts[5].sum(axis=0).tolist()
    simple_exclusions = []
    certificates = []
    for drop in range(-1, m):
        if drop in pairs[p] + pairs[q]:
            continue
        leave = None if drop == -1 else names[drop]
        x = (gaps[drop + 1, :, 0] + start_x).tolist()
        y = (gaps[drop + 1, :, 1] + start_y).tolist()
        forms = [
            *qualify.tolist(), [-v for v in x],
            [c - b for c, b in zip(cap, y)], [-a - b for a, b in zip(x, y)],
        ]
        if drop == witness[1]:
            assert min(dot(witness[2], row) for row in forms) >= 0
        proof = excluded(np.asarray(forms))
        if proof is not None:
            simple_exclusions.append(dict(withdrawn=leave, proof=proof))
            continue
        polygon = active_vertices(forms)
        assert polygon
        certificates.append(dict(
            withdrawn=leave, forms=forms, left_first=x, left_second=y, caps=cap,
            **integer_grid_certificate(polygon, x, y, cap),
        ))
    assert certificates
    drop = witness[1]
    return dict(
        tag=tag, margin=str(margin),
        directions=[[names[k] for k in pair] for pair in (pairs[p], pairs[q])],
        fractional_witness=dict(withdrawn=None if drop == -1 else names[drop], weight=witness[2]),
        continuously_infeasible_releases=simple_exclusions,
        integer_grid_certificates=certificates,
    )


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    paths = sorted(path for path in args.output.glob("*.json.gz") if not path.name.endswith(".verified.json.gz"))
    assert len(paths) == 12
    results = []
    for path in paths:
        data = read_json(path)
        integral = {(p, q): level for p, q, level, *_ in data["witnesses"]["integer"]}
        for p, q, top, *witness in data["witnesses"]["fractional"]:
            for level in range(integral.get((p, q), -1) + 1, top + 1):
                result = confirm_exception(data, args.inputs, p, q, level, [top, *witness])
                results.append(result)
                print(result["tag"], result["margin"], result["directions"],
                      "validated integer exclusion across all surviving exits", flush=True)
    (args.output / "fractional_certificate.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

