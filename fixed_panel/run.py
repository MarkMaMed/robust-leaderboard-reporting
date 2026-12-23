"""Exact fixed-reference versus dynamic rank retention for the twelve primary views."""

import argparse
import csv
import hashlib
import json
import sys
from contextlib import chdir
from itertools import combinations
from pathlib import Path

import numpy as np


def threshold_delta(gap, denominator):
    """Integer sign of original lead minus one quarter."""
    return 4 * gap - denominator


def qualifying_vertices(slack):
    """Homogeneous nonnegative coordinates for one clipped simplex."""
    g = len(slack)
    for i in np.flatnonzero(slack >= 0):
        weight = np.zeros(g, dtype=np.int64)
        weight[i] = 1
        yield weight
    for i in np.flatnonzero(slack > 0):
        for j in np.flatnonzero(slack < 0):
            weight = np.zeros(g, dtype=np.int64)
            weight[i], weight[j] = -slack[j], slack[i]
            yield weight


def passes_reverse_clip(slack, proposed_gap):
    """Independently exclude a failure by maximizing original slack over gap <= 0."""
    bad = ((proposed_gap <= 0) & (slack >= 0)).any(axis=1)
    for i, j in combinations(range(len(slack)), 2):
        left, right = proposed_gap[:, i], proposed_gap[:, j]
        slack_at_crossing = right * slack[i] - left * slack[j]
        bad |= (left < 0) & (right > 0) & (slack_at_crossing >= 0)
        bad |= (left > 0) & (right < 0) & (slack_at_crossing <= 0)
    return ~bad


def allowed_gap(gap, space):
    if space == "equal":
        return gap.sum(axis=-1, keepdims=True)
    return gap


def superset_closure(flags, bits):
    """flags[S] after closure means some original flagged set is contained in S."""
    for bit in bits:
        grid = flags.reshape(-1, 2, int(bit))
        grid[:, 1] |= grid[:, 0]


def total_objectives(C, n, masks, bits, space):
    """Each column is a full-board eligible direction. Rows are panel masks."""
    g, m, _ = C.shape
    # Bound both homogeneous dot products and reverse-clipping cross products.
    rank_bound = int(n) * g * m
    assert 2 * rank_bound * (4 * rank_bound + n * g) < 2**63
    denominator = n * g if space == "equal" else n
    ids = np.arange(len(masks), dtype=np.int64)
    full = len(masks) - 1
    score_sums = (masks @ C.reshape(g * m, m).T).reshape(-1, g, m)
    pairs, fixed, unbounded, capped = [], [], [], []
    small_drop = masks.sum(axis=1) <= 2
    for a in range(m):
        for b in range(m):
            contribution = C[:, b, :] - C[:, a, :]
            slack = threshold_delta(
                allowed_gap(score_sums[full, :, b] - score_sums[full, :, a], space),
                denominator,
            )
            if not (slack >= 0).any():
                continue
            pairs.append((a, b))
            vertices = np.array(list(qualifying_vertices(slack)))
            projected = allowed_gap(score_sums[:, :, b] - score_sums[:, :, a], space)
            keeps_sign = (projected @ vertices.T > 0).all(axis=1)
            np.testing.assert_array_equal(keeps_sign, passes_reverse_clip(slack, projected))
            assert keeps_sign[full] and not keeps_sign[0]
            fixed.append(keeps_sign)

            # For an original lead to fail dynamically, both endpoints stay.
            # Index the same roster gaps by the complementary withdrawal masks.
            endpoints = bits[a] | bits[b]
            failed_drop = ~keeps_sign[::-1] & ((ids & endpoints) == 0)
            fail_capped = failed_drop & small_drop
            superset_closure(fail_capped, bits)
            superset_closure(failed_drop, bits)
            capped.append(~fail_capped[::-1])
            unbounded.append(~failed_drop[::-1])

            # Check the unlimited result independently with the positive-removal
            # cover formula over the same weights and every anchor mask.
            if space == "equal":
                contribution = contribution.sum(axis=0, keepdims=True)
            weighted = vertices @ contribution
            removable = np.maximum(weighted, 0)
            removable[:, [a, b]] = 0
            floor = weighted.sum(axis=1) - removable.sum(axis=1)
            via_cover = (floor + masks @ removable.T > 0).all(axis=1)
            np.testing.assert_array_equal(via_cover, unbounded[-1])

    return np.asarray(pairs), np.column_stack(fixed), np.column_stack(unbounded), np.column_stack(capped)


def check_arithmetic():
    slack = threshold_delta(np.array([2, 0]), 4)
    proposals = np.array([[1, -1], [2, -1], [1, -2], [0, 1]])
    expected = [False, True, False, False]
    vertices = np.array(list(qualifying_vertices(slack)))
    np.testing.assert_array_equal((proposals @ vertices.T > 0).all(axis=1), expected)
    np.testing.assert_array_equal(passes_reverse_clip(slack, proposals), expected)
    boundary = threshold_delta(np.array([1, 1]), 4)
    np.testing.assert_array_equal(passes_reverse_clip(boundary, proposals), [False] * 4)

    # A single strict order a < b < c. Panel {c} ties a and b; a dynamic
    # roster containing both endpoints still orders them in their original direction.
    raw = np.array([[[1, 2, 3]]])
    C = (raw[..., None] > raw[..., None, :]).sum(axis=0, dtype=np.int64)
    bits = 1 << np.arange(3, dtype=np.int64)
    masks = (np.arange(8)[:, None] & bits != 0).astype(np.int64)
    pairs, fixed, dynamic, capped = total_objectives(C, 1, masks, bits, "simplex")
    ab = np.flatnonzero((pairs == [0, 1]).all(axis=1))[0]
    assert not fixed[4, ab] and dynamic[4, ab] and capped[4, ab]
    assert fixed[1, ab] and not fixed[2, ab] and fixed[7, ab]


def pinned_raw_views(bundle, raw_root):
    """Use the bundle's parser with the original pinned sources, verified by digest."""
    sources = json.loads((bundle / "sources.json").read_text())
    filenames = {
        filename for filename in sources
        if Path(filename).parent == Path("inputs") and "_performance_top" in filename
    }
    local_names = {
        f"inputs/{path.name}" for path in (raw_root / "inputs").glob("*_performance_top*.csv")
    }
    assert filenames == local_names and len(filenames) == 12
    for filename in sorted(filenames):
        observed = hashlib.sha256((raw_root / filename).read_bytes()).hexdigest()
        assert observed == sources[filename]["sha256"], filename
    sys.path.insert(0, str(bundle / "src"))
    from data import wei

    with chdir(raw_root):
        return {tag: (R, names, criteria) for tag, R, names, criteria, _, _ in wei()}


def project_from_raw(R, panel):
    """Independent direct projection via binary search in sorted raw reference ranks."""
    from scipy.stats import rankdata

    n, g, m = R.shape
    if len(panel) == m:
        return rankdata(R, axis=-1, method="min").sum(axis=0).astype(np.int64)
    flattened = R.reshape(n * g, m)
    reference = np.sort(flattened[:, panel], axis=1)
    rank = np.empty_like(flattened)
    for i, row in enumerate(reference):
        rank[i] = 1 + np.searchsorted(row, flattened[i], side="left")
    return rank.reshape(n, g, m).sum(axis=0)


def verify_raw_count(R, C):
    n, _, m = R.shape
    direct = (R[..., None] > R[..., None, :]).sum(axis=0, dtype=np.int64)
    np.testing.assert_array_equal(direct, C)
    np.testing.assert_array_equal(project_from_raw(R, np.arange(m)), n + C.sum(axis=-1))


def best_mask(scores, ids):
    optima = ids[scores[ids] == scores[ids].max()]
    return int(optima[0]), len(optima)


def labels(mask, bits, names):
    return "|".join(name for bit, name in zip(bits, names) if mask & bit)


def load_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def evaluate(tag, C, n, names, space, archived, archived_cap, R):
    g, m, _ = C.shape
    assert m == len(names) and m <= 18 and names == sorted(names)
    bits = 1 << np.arange(m, dtype=np.int64)
    ids = np.arange(1 << m, dtype=np.int64)
    masks = (ids[:, None] & bits != 0).astype(np.int64)
    sizes = masks.sum(axis=1)
    budget = m // 2
    half = ids[sizes == budget]
    at_most_half = ids[sizes <= budget]
    pairs, fixed, dynamic, capped = total_objectives(C, n, masks, bits, space)
    fixed_count, dynamic_count, capped_count = (x.sum(axis=1) for x in (fixed, dynamic, capped))
    eligible = len(pairs)
    f, f_ties = best_mask(fixed_count, half)
    f_at_most, _ = best_mask(fixed_count, at_most_half)
    d, d_ties = best_mask(dynamic_count, half)
    c, c_ties = best_mask(capped_count, half)
    top = int(bits[np.argsort(C.sum(axis=(0, 2)), kind="stable")[:budget]].sum())

    expected = (eligible, int(dynamic_count[d]), d_ties, labels(d, bits, names))
    assert expected == (
        int(archived["N"]), int(archived["optimal"]), int(archived["n_opt"]), archived["opt_set"]
    ), tag
    if archived_cap:
        assert (eligible, int(capped_count[c]), c_ties, labels(c, bits, names)) == (
            int(archived_cap["eligible"]),
            int(archived_cap["exact"]),
            int(archived_cap["optimum_count"]),
            archived_cap["exact_anchors"],
        ), tag
    full_mask = ids[-1]
    assert eligible == fixed_count[full_mask] == dynamic_count[full_mask] == capped_count[full_mask]
    assert (capped >= dynamic).all()
    if R is not None:
        for panel in sorted({f, f_at_most, d, c, top, full_mask}):
            actual = project_from_raw(R, np.flatnonzero(masks[panel]))
            np.testing.assert_array_equal(actual, n + C @ masks[panel])

    return {
        "tag": tag,
        "space": space,
        "n": n,
        "g": g,
        "m": m,
        "budget": budget,
        "half_panels": len(half),
        "eligible": eligible,
        "fixed_half": int(fixed_count[f]),
        "fixed_half_ties": f_ties,
        "fixed_half_panel": labels(f, bits, names),
        "fixed_at_most_half": int(fixed_count[f_at_most]),
        "fixed_at_most_half_panel_size": int(sizes[f_at_most]),
        "fixed_minimum_full_cover_panel_size": int(sizes[fixed_count == eligible].min()),
        "fixed_top": int(fixed_count[top]),
        "fixed_random_num": int(fixed_count[half].sum()),
        "fixed_at_dynamic_half_optimum": int(fixed_count[d]),
        "dynamic_half": int(dynamic_count[d]),
        "dynamic_half_ties": d_ties,
        "dynamic_half_anchors": labels(d, bits, names),
        "dynamic_at_fixed_half_optimum": int(dynamic_count[f]),
        "both_fixed_and_dynamic_half": int((fixed[f] & dynamic[d]).sum()),
        "dynamic_cap2_half": int(capped_count[c]),
        "dynamic_cap2_half_ties": c_ties,
        "dynamic_cap2_half_anchors": labels(c, bits, names),
        "both_fixed_and_dynamic_cap2_half": int((fixed[f] & capped[c]).sum()),
        "frozen_original": int(fixed_count[full_mask]),
    }


def aggregate(rows):
    from fractions import Fraction

    fields = (
        "m", "budget", "half_panels", "eligible", "fixed_half", "fixed_at_most_half",
        "fixed_minimum_full_cover_panel_size", "fixed_top", "fixed_at_dynamic_half_optimum",
        "dynamic_half", "dynamic_at_fixed_half_optimum", "both_fixed_and_dynamic_half",
        "dynamic_cap2_half", "both_fixed_and_dynamic_cap2_half", "frozen_original",
    )
    for space in ("simplex", "equal"):
        subset = [r for r in rows if r["space"] == space]
        out = {"space": space, **{field: sum(r[field] for r in subset) for field in fields}}
        expectation = sum(Fraction(r["fixed_random_num"], r["half_panels"]) for r in subset)
        out["fixed_random_fraction"] = str(expectation)
        out["fixed_random"] = float(expectation)
        yield out


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not __debug__:
        raise SystemExit("Run without -O so verification checks execute.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--raw-root", type=Path, help="Optional parent of pinned inputs/ for raw checks")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)

    check_arithmetic()
    coverage = {
        (r["tag"], r["space"]): r for r in load_csv(bundle / "results" / "coverage.csv")
        if not r["tag"].startswith("ae_") and int(r["k"]) == int(r["m"]) // 2
    }
    caps = {
        (r["tag"], r["space"]): r for r in load_csv(bundle / "bounded" / "views.csv")
        if r["cap"] == "2"
    }
    views = sorted({tag for tag, _ in coverage})
    assert len(views) == 12
    raw_views = pinned_raw_views(bundle, args.raw_root.resolve()) if args.raw_root else {}
    if args.raw_root:
        assert sorted(raw_views) == views
    results = []
    for tag in views:
        info = json.loads((bundle / "results" / f"{tag}.json").read_text())
        with np.load(bundle / "results" / f"{tag}.npz") as data:
            C = data["C"]
        summary = info["summary"]
        n, g, m = (summary[key] for key in ("n", "g", "m"))
        assert C.shape == (g, m, m) and C.dtype == np.int64 and C.min() == 0 and C.max() <= n
        assert (C + C.transpose(0, 2, 1) <= n).all()
        assert (np.diagonal(C, axis1=1, axis2=2) == 0).all()
        R = None
        if raw_views:
            R, names, criteria = raw_views[tag]
            assert R.shape == (n, g, m) and names == info["names"] and criteria == info["criteria"]
            verify_raw_count(R, C)
        for space, archived_space in (("simplex", "simplex"), ("equal", "uniform")):
            result = evaluate(
                tag, C, n, info["names"], space, coverage[tag, archived_space],
                caps.get((tag, archived_space)), R,
            )
            results.append(result)
        print(f"Verified {tag}" + (" from pinned raw ranks" if raw_views else ""), flush=True)
    summaries = list(aggregate(results))
    write_csv(output / "views.csv", results)
    write_csv(output / "aggregate.csv", summaries)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
