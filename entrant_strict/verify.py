"""Reconstruct every reported graph-edge witness from raw case orders."""
from argparse import ArgumentParser
from collections import defaultdict
from csv import DictWriter
from fractions import Fraction
from functools import lru_cache
from gzip import open as gzip_open
from itertools import combinations, product
import json
from random import Random
from time import monotonic

import numpy as np

from data import wei
from run import OUT, form, frontier, pareto, generating_simplex, eligible_poly, search

POINTS = list(product((-1, 0, 1), repeat=2))
TYPES = []
for mask in range(512):
    points = [p for i, p in enumerate(POINTS) if mask & (1 << i)]
    TYPES.append(sorted(p for p in points if not any(
        q != p and q[0] <= p[0] and q[1] <= p[1] for q in points
    )))
DELTA = [(1, 1), (1, 2), (2, 1), (2, 2)]


def choose_steps(x, y, total):
    # x=A+B+2C+2D and y=A+2B+C+2D. Eliminate C and bound D.
    diff = y - x
    for b in range(max(0, diff), min(total[1], total[2] + diff) + 1):
        c = b - diff
        rem = x - b - 2 * c
        d = max(0, (rem - total[0] + 1) // 2)
        if d <= min(total[3], rem // 2):
            a = rem - 2 * d
            assert 0 <= a <= total[0] and 0 <= c <= total[2]
            return [a, b, c, d]
    raise AssertionError((x, y, total))


def reconstruct(ranks, a, b, c, d, sums):
    # Use actual threshold scores. Any negative side of a threshold is
    # determined by which distinct endpoint-value levels precede it.
    ends = ranks[:, :, [a, b, c, d]]
    thresholds = np.sort(ends, axis=2)
    beats = thresholds[..., None] < ends[:, :, None, :]
    x = beats[..., 1].astype(np.int16) - beats[..., 0]
    y = beats[..., 3].astype(np.int16) - beats[..., 2]
    codes = np.bitwise_or.reduce(1 << ((x + 1) * 3 + y + 1), axis=2)
    entrant = np.empty(ends.shape[:2], ranks.dtype)
    for j, (wanted_x, wanted_y) in enumerate(sums):
        types = [TYPES[z] for z in codes[:, j]]
        steps = [
            None if len(p) == 1 else (p[1][0] - p[0][0], p[0][1] - p[1][1])
            for p in types
        ]
        total = {step: 0 for step in DELTA}
        low_x = low_ys = 0
        for pts, step in zip(types, steps):
            low_x += pts[0][0]
            low_ys += pts[0][1]
            if step is not None:
                total[step] += len(pts) - 1
        left = dict(zip(DELTA, choose_steps(wanted_x - low_x, low_ys - wanted_y, list(total.values()))))
        for i, (pts, step) in enumerate(zip(types, steps)):
            k = 0 if step is None else min(len(pts) - 1, left[step])
            if step is not None:
                left[step] -= k
            want_x, want_y = pts[k]
            spot = next(k for k in range(4) if x[i, j, k] == want_x and y[i, j, k] == want_y)
            entrant[i, j] = thresholds[i, j, spot]
        assert not any(left.values())
    return entrant


def pop(bits):
    while bits:
        one = bits & -bits
        yield one.bit_length() - 1
        bits ^= one


def verify_optimum(vertex_count, edges, chosen):
    adjacent = [0] * vertex_count
    for a, b in edges:
        adjacent[a] |= 1 << b
        adjacent[b] |= 1 << a
    chosen_mask = sum(1 << k for k in chosen)
    assert len(chosen) == chosen_mask.bit_count() and max(chosen) < vertex_count
    assert all(not adjacent[k] & chosen_mask for k in chosen)

    @lru_cache(None)
    def independent_at_least(left, required):
        while required > 0:
            if left.bit_count() < required:
                return False
            isolated = 0
            for v in pop(left):
                degree = (left & adjacent[v]).bit_count()
                if degree == 1:
                    left &= ~((1 << v) | adjacent[v])
                    required -= 1
                    break
                if degree == 0:
                    isolated |= 1 << v
            else:
                if isolated:
                    left ^= isolated
                    required -= isolated.bit_count()
                    continue
                break
        if required <= 0:
            return True
        # Partition the conflict graph into cliques, each usable at most once.
        rest = left
        for _ in range(required - 1):
            pool = rest
            while pool:
                v = max(pop(pool), key=lambda k: (pool & adjacent[k]).bit_count())
                rest ^= 1 << v
                pool &= adjacent[v]
            if not rest:
                return False
        v = max(pop(left), key=lambda k: (left & adjacent[k]).bit_count())
        rest = left ^ (1 << v)
        return independent_at_least(rest & ~adjacent[v], required - 1) or independent_at_least(rest, required)

    assert not independent_at_least((1 << vertex_count) - 1, len(chosen) + 1)
    return independent_at_least.cache_info().currsize


def verify(record, ranks, names):
    t0 = monotonic()
    n, g, m = ranks.shape
    assert names == record["names"]
    space = record["space"]
    # Competition ranks recomputed directly from each raw incumbent roster.
    total = np.zeros((m + 1, g, m), dtype=np.int64)
    for drop in range(-1, m):
        keep = [k for k in range(m) if k != drop]
        total[drop + 1] = (ranks[:, :, :, None] > ranks[:, :, None, keep]).sum(axis=(0, 3))
    original = total[0]
    pairs = record["pairs"]
    axes = (original[:, None, :] - original[:, :, None])
    if space == "near":
        axes = g * axes + 3 * axes.sum(axis=0)
    threshold = n if space == "simplex" else 4 * g * n
    assert pairs == np.argwhere(4 * axes.max(axis=0) >= threshold).tolist()
    cache = set()
    rows = []
    for policy, fields in record["results"].items():
        start = monotonic()
        assert len(fields["risky"]) + fields["zero"] == fields["eligible"] == len(pairs)
        assert len(fields["chosen"]) == fields["one"]
        edges = {(p, q) for p, q, *_ in fields["witnesses"]}
        assert len(edges) == len(fields["witnesses"]) == fields["edges"]
        for p, d, w in fields["risky"]:
            a, b = pairs[p]
            assert a != d and b != d
            assert len(w) == g and min(w) >= 0 and sum(w) > 0
            assert space == "simplex" or 4 * g * min(w) >= 3 * sum(w)
            assert sum(4 * v * int(o) for v, o in zip(w, original[:, b] - original[:, a])) >= n * sum(w)
            if policy == "deletion":
                assert d != -1
                term = 0
            else:
                entrant = np.where(ranks[:, :, b] < ranks[:, :, a], ranks[:, :, b], ranks.max(axis=2))
                term = (entrant < ranks[:, :, b]).sum(axis=0) - (entrant < ranks[:, :, a]).sum(axis=0)
            gap = total[d + 1, :, b] - total[d + 1, :, a] + term
            assert sum(v * int(z) for v, z in zip(w, gap)) < 0
        for p, q, drop, w, sums in fields["witnesses"]:
            assert p < q
            assert policy != "addition" or (drop == -1 and sums is not None)
            assert policy != "deletion" or (drop != -1 and sums is None)
            key = (p, q, drop, tuple(w), None if sums is None else tuple(map(tuple, sums)))
            if key in cache:
                continue
            cache.add(key)
            a, b = pairs[p]
            c, d = pairs[q]
            ends = [a, b, c, d]
            assert drop not in ends
            assert len(w) == g and min(w) >= 0 and sum(w) > 0
            assert space == "simplex" or 4 * g * min(w) >= 3 * sum(w)
            raw = original[:, ends]
            surviving = total[drop + 1][:, ends]
            if sums is not None:
                entrant = reconstruct(ranks, a, b, c, d, sums)
                # Recompute competition-rank changes from the explicit
                # old roster and the entrant's raw threshold score vector.
                precedes = (entrant[:, :, None] < ranks[:, :, ends]).sum(axis=0)
                assert np.array_equal(np.asarray(sums), precedes[:, [1, 3]] - precedes[:, [0, 2]])
                surviving = surviving + precedes
            for i, j in ((0, 1), (2, 3)):
                assert sum(v * int(z) for v, z in zip(w, raw[:, j] - raw[:, i])) * 4 >= n * sum(w)
                assert sum(v * int(z) for v, z in zip(w, surviving[:, j] - surviving[:, i])) < 0
        upper_nodes = verify_optimum(len(pairs), edges, fields["chosen"])
        print(record["tag"], space, policy, len(edges), "edges", upper_nodes,
              "upper-bound states", round(monotonic() - start, 2), "sec", flush=True)
        rows.append(dict(tag=record["tag"], space=space, policy=policy, **{
            k: fields[k] for k in ("eligible", "zero", "one", "greedy", "edges", "nodes")
        }, upper_nodes=upper_nodes))
    print(record["tag"], space, len(cache), "witnesses; elapsed", round(monotonic() - t0, 2), flush=True)
    return rows


def strict_active_boundaries(forms, g, strict_count=2):
    # Independent activation oracle. All returned points have rational weights.
    found_slack = [False] * strict_count
    for base in combinations(forms, g - 1):
        a = [[Fraction(x) for x in row] + [Fraction(0)] for row in base]
        a.append([Fraction(1)] * (g + 1))
        for k in range(g):
            pivot = next((i for i in range(k, g) if a[i][k]), None)
            if pivot is None:
                break
            a[k], a[pivot] = a[pivot], a[k]
            den = a[k][k]
            a[k] = [x / den for x in a[k]]
            for i in range(g):
                if i != k:
                    fac = a[i][k]
                    a[i] = [x - fac * y for x, y in zip(a[i], a[k])]
        else:
            w = [row[-1] for row in a]
            values = [sum(x * y for x, y in zip(w, form)) for form in forms]
            if min(values) >= 0:
                for i, value in enumerate(values[-strict_count:]):
                    found_slack[i] |= value > 0
                if all(found_slack):
                    return True
    return False


def fixture():
    rng = Random(711203)
    nodes = defaultdict(int)
    positive = 0
    for case in range(600):
        space = "simplex" if case < 300 else "near"
        g = 2 + case % 2
        n = 2 + case % 2
        r = np.array([rng.randrange(3) for _ in range(n * g * 4)]).reshape(n, g, 4)
        cuts = [[
            {(int(t < b) - int(t < a), int(t < d) - int(t < c)) for t in range(3)}
            for a, b, c, d in r[:, j]
        ] for j in range(g)]
        all_sums = [
            {tuple(map(sum, zip(*u))) for u in product(*crit)}
            for crit in cuts
        ]
        codes = [[sum(1 << POINTS.index(p) for p in pts) for pts in c] for c in cuts]
        fronts = [frontier(np.array(code)) for code in codes]
        assert all(f == pareto(s) for f, s in zip(fronts, all_sums))
        x = np.array([rng.randrange(-1, 3) for _ in range(g)])
        y = np.array([rng.randrange(-1, 3) for _ in range(g)])
        f = [tuple(rng.randrange(-2, 3) for _ in range(g)) for _ in range(2)]
        identity = [tuple(int(i == j) for j in range(g)) for i in range(g)]
        base = eligible_poly(eligible_poly(generating_simplex(g), form(f[0], space), g),
                             form(f[1], space), g + 1)
        result = search(base, x, y, fronts, space, nodes)
        expect = False
        for ans in product(*all_sums):
            px = [int(a) + b[0] for a, b in zip(x, ans)]
            py = [int(a) + b[1] for a, b in zip(y, ans)]
            if strict_active_boundaries(
                [*identity, *(form(row, space) for row in (*f, [-v for v in px], [-v for v in py]))], g
            ):
                expect = True
                break
        assert (result is not None) == expect
        positive += expect
        if result:
            reconstruct(r, 0, 1, 2, 3, result[1])
    # At fixed 3:1 weights, a fractional split reverses both gaps
    # strictly, and either integral cut leaves one lead intact.
    simplex = generating_simplex(2)
    fixed = eligible_poly(eligible_poly(simplex, (1, -3), 2), (-1, 3), 3)
    fronts = [[(-1, 0), (0, -1)], [(0, 0)]]
    equal_gaps = np.array([0, 1])
    old_boxes = nodes["boxes"]
    assert search(fixed, equal_gaps, equal_gaps, fronts, "simplex", nodes) is None
    assert nodes["boxes"] == old_boxes + 3
    # Strict slack may require mixing vertices: each endpoint of this
    # simplex makes one gap exactly zero.
    mixed = search(simplex, np.array([-1, 0]), np.array([0, -1]), [[(0, 0)]] * 2, "simplex", nodes)
    assert mixed[0] == (1, 1)
    assert search(simplex, np.array([0, 0]), np.array([0, -1]), [[(0, 0)]] * 2, "simplex", nodes) is None
    print("Exhaustive entrant-and-weight fixtures", 603, "jointly feasible", positive + 1, dict(nodes), flush=True)


if __name__ == "__main__":
    arg = ArgumentParser()
    arg.add_argument("--tags", nargs="*")
    arg.add_argument("--fixtures-only", action="store_true")
    arg.add_argument("--spaces", nargs="+", choices=("simplex", "near"), default=["simplex", "near"])
    args = arg.parse_args()
    fixture()
    if args.fixtures_only:
        raise SystemExit
    rows = []
    for tag, ranks, names, *_ in wei():
        if args.tags is not None and tag not in args.tags:
            continue
        for space in args.spaces:
            with gzip_open(OUT / f"{tag}.{space}.json.gz", "rt") as stream:
                rec = json.load(stream)
            rows.extend(verify(rec, ranks, names))
    if args.tags is None:
        with (OUT / "views.csv").open("w", newline="") as stream:
            writer = DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        totals = defaultdict(lambda: defaultdict(int))
        for row in rows:
            agg = totals[row["space"], row["policy"]]
            for k in ("eligible", "zero", "one", "greedy", "edges", "nodes", "upper_nodes"):
                agg[k] += row[k]
        with (OUT / "totals.csv").open("w", newline="") as stream:
            writer = DictWriter(stream, fieldnames=["space", "policy", *next(iter(totals.values()))])
            writer.writeheader()
            writer.writerows(dict(space=s, policy=p, **stats) for (s, p), stats in totals.items())

