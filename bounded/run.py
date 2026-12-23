"""Exact half-budget certificates under one, two, three, or unlimited withdrawals."""

import csv
import json
from fractions import Fraction
from itertools import combinations, groupby
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from core import cert, masks
from data import wei


ROOT = Path("bounded")
CAPS = (1, 2, 3, "all")
SPACES = ("near", "simplex")
TAU = Fraction(1, 4)


def bounded_witnesses(vertices, a, b, bits):
    """Collect masks of at most three positive contributions that cause a loss."""
    witnesses = [set() for _ in range(3)]
    for _, _, _, z, _ in vertices:
        target = int(z.sum())
        pos = [i for i in np.flatnonzero(z > 0) if i != a and i != b]
        for k, found in enumerate(witnesses, 1):
            for subset in combinations(pos, k):
                if sum(int(z[i]) for i in subset) >= target:
                    found.add(sum(int(bits[i]) for i in subset))
    return witnesses


def superset_closure(xs, m):
    """After the transform, xs[S] means some subset of S was initially set."""
    for j in range(m):
        grid = xs.reshape(-1, 2, 1 << j)
        grid[:, 1] |= grid[:, 0]


def coverage(C, n, space, B, ids, bits):
    """Return the certified directions under every cap and anchor mask."""
    compiled = cert(C, n, space, TAU)
    pairs = compiled["pairs"]
    m = len(bits)
    certified = np.ones((4, len(ids), len(pairs)), dtype=bool)
    witnesses = {}
    by_pair = {
        pair: list(rows)
        for pair, rows in groupby(compiled["meta"], key=lambda row: row[:2])
    }
    for i, (a, b) in enumerate(pairs):
        rows = by_pair.get((a, b), [])
        if not rows:
            continue
        found = bounded_witnesses(rows, a, b, bits)
        witnesses[a, b] = found
        fail = np.zeros(len(ids), dtype=bool)
        for k, drop_masks in enumerate(found):
            fail[list(drop_masks)] = True
            if drop_masks:
                superset_closure(fail, m)
            certified[k, :, i] = ~fail[ids[-1] ^ ids]
        v = np.asarray([np.maximum(z, 0) for _, _, _, z, _ in rows])
        v[:, [a, b]] = 0
        rhs = np.asarray([row[-1] for row in rows])
        certified[3, :, i] = (B @ v.T >= rhs).all(axis=1)
    assert (certified[1:] <= certified[:-1]).all()
    return np.asarray(pairs), certified, witnesses


def best_choices(cost, top, half, bits, budget):
    optima = half[cost[half] == cost[half].max()]
    greedy = 0
    for _ in range(budget):
        extensions = greedy | bits[(greedy & bits) == 0]
        greedy = extensions[cost[extensions].argmax()]
    return {"exact": int(optima[0]), "greedy": int(greedy), "top": int(top)}, len(optima)


def applicability(certified, pairs, half, bits, cap):
    """Minimize the number of still-present certificates for each anchor set."""
    endpoints = bits[pairs[:, 0]] | bits[pairs[:, 1]]
    if cap == "all":
        return (certified[half] & ((half[:, None] & endpoints) == endpoints)).sum(axis=1)
    drop_masks = np.asarray([sum(s) for s in combinations(bits, cap)])
    legal = (half[:, None] & drop_masks) == 0
    lose_endpoint = (drop_masks[:, None] & endpoints) != 0
    # These float32 products sum fewer than 200 zeros and ones, exactly.
    counts = certified[half].sum(axis=1)
    lost = certified[half].astype("float32") @ lose_endpoint.T.astype("float32")
    lost[~legal] = -1
    assert legal.any(axis=1).all()
    return counts - lost.max(axis=1).astype(np.int64)


def verify(R, space, pairs, certified, witnesses, bits, full):
    """Independently rerank raw rows and clip the opposite halfspace."""
    n, g, m = R.shape
    eye = np.eye(g, dtype=np.int64)
    domain = eye if space == "simplex" else 3 + g * eye
    full_rank_sums = rankdata(R, axis=2, method="min").sum(axis=0).astype(np.int64)
    p = 4 * (domain @ (full_rank_sums[:, None, :] - full_rank_sums[:, :, None]).reshape(g, -1))
    p -= n * domain.sum(axis=1, keepdims=True)
    p = p.reshape(g, m, m)
    assert set(map(tuple, pairs)) == set(map(tuple, np.argwhere((p >= 0).any(axis=0)))) - {
        (a, a) for a in range(m)
    }
    p = p[:, pairs[:, 0], pairs[:, 1]]
    depths = m - 2 if full else 3
    direct_minimal = [set() for _ in pairs]
    checked = 0
    for k in range(1, depths + 1):
        for drop in combinations(range(m), k):
            drop_mask = sum(int(bits[i]) for i in drop)
            kept = np.array([i for i in range(m) if i not in drop])
            keep_pair = (bits[pairs[:, 0]] | bits[pairs[:, 1]]) & drop_mask == 0
            rank_sums = np.zeros((g, m), dtype=np.int64)
            rank_sums[:, kept] = rankdata(R[:, :, kept], axis=2, method="min").sum(axis=0)
            q = domain @ (rank_sums[:, pairs[:, 1]] - rank_sums[:, pairs[:, 0]])
            bad = ((q <= 0) & (p >= 0)).any(axis=0)
            for i, j in combinations(range(g), 2):
                score = q[j] * p[i] - q[i] * p[j]
                bad |= (q[i] < 0) & (q[j] > 0) & (score >= 0)
                bad |= (q[j] < 0) & (q[i] > 0) & (score <= 0)
            for pair_index in np.flatnonzero(bad & keep_pair):
                prior = direct_minimal[pair_index]
                if not any(w & drop_mask == w for w in prior):
                    prior.add(drop_mask)
            checked += int(keep_pair.sum())
    for i, pair in enumerate(map(tuple, pairs)):
        found = set().union(*witnesses.get(pair, [set()]))
        minimal = {w for w in found if not any(v != w and v & w == v for v in found)}
        assert minimal == {w for w in direct_minimal[i] if w.bit_count() <= 3}
        # Compare pair-level certificates directly against the independently
        # reconstructed withdrawals, for every anchor set.
        anchors = np.arange(1 << m)
        for cap_index, cap in enumerate(CAPS if full else CAPS[:-1]):
            expected = np.ones(len(anchors), dtype=bool)
            for w in direct_minimal[i]:
                if cap == "all" or w.bit_count() <= cap:
                    expected &= anchors & w != 0
            assert np.array_equal(expected, certified[cap_index, :, i])
    return checked


def evaluate(tag, R, names, existing):
    n, g, m = R.shape
    C = np.load("results/" + tag + ".npz")["C"]
    ids = np.arange(1 << m)
    bits = 1 << np.arange(m)
    B = masks(m)
    budget = m // 2
    half = ids[B.sum(axis=1) == budget]
    top = bits[np.argsort(C.sum((0, 2)), kind="stable")[:budget]].sum()
    output = []
    for space in SPACES:
        pairs, certified, witnesses = coverage(C, n, space, B, ids, bits)
        N = len(pairs)
        counts = certified.sum(axis=2)
        all_policy, _ = best_choices(counts[-1], top, half, bits, budget)
        if tag in {"chemical_combo_100", "cellular_iid_100"}:
            checked = verify(R, space, pairs, certified, witnesses, bits, tag == "chemical_combo_100")
            print(f"Independent raw reranking: {tag} {space}, {checked:,} roster-direction checks", flush=True)
        for k, cap in enumerate(CAPS):
            score = counts[k]
            policies, n_opt = best_choices(score, top, half, bits, budget)
            present = applicability(certified[k], pairs, half, bits, cap)
            working = ids[score == N]
            minimum = B[working].sum(axis=1).min()
            forced = np.flatnonzero(score[ids[-1] ^ bits] < N)
            assert np.array_equal(np.flatnonzero(B[working].min(axis=0)), forced)
            row = dict(
                tag=tag, space=space, cap=cap, m=m, budget=budget, eligible=N,
                vulnerable_unanchored=int(N - score[0]), full_minimum=int(minimum),
                forced=len(forced), forced_models="|".join(names[i] for i in forced),
                optimum_count=n_opt, half_subsets=len(half),
                full_at_half=int(score[policies["exact"]] == N),
            )
            clawback = score - counts[-1]
            row["random"] = float(score[half].mean())
            row["random_num"] = int(score[half].sum())
            row["random_applicable"] = float(present.mean())
            row["random_applicable_num"] = int(present.sum())
            row["random_clawback"] = float(clawback[half].mean())
            row["random_clawback_num"] = int(clawback[half].sum())
            for label, mask in policies.items():
                row[label] = int(score[mask])
                row[label + "_applicable"] = int(present[np.searchsorted(half, mask)])
                row[label + "_clawback"] = int(clawback[mask])
                row[label + "_under_all"] = int(counts[-1, mask])
                row[label + "_all_policy_under_cap"] = int(score[all_policy[label]])
                row[label + "_anchors"] = "|".join(names[j] for j in np.flatnonzero(B[mask]))
            if cap == "all":
                prior = existing[tag, space]
                for ours, old in [("exact", "optimal"), ("greedy", "greedy"), ("top", "top"), ("random", "random")]:
                    assert abs(row[ours] - float(prior[old])) < 1e-9
                assert row["exact_anchors"] == prior["opt_set"]
                assert row["greedy_anchors"] == prior["greedy_set"]
            output.append(row)
    return output


def aggregate(rows):
    result = []
    for space in SPACES:
        for cap in CAPS:
            views = [row for row in rows if row["space"] == space and row["cap"] == cap]
            fields = ("budget", "eligible", "vulnerable_unanchored", "full_minimum", "forced", "full_at_half")
            ans = {"space": space, "cap": cap}
            ans.update({key: sum(row[key] for row in views) for key in fields})
            for label in ("exact", "greedy", "top"):
                for suffix in ("", "_applicable", "_clawback", "_under_all", "_all_policy_under_cap"):
                    key = label + suffix
                    ans[key] = sum(row[key] for row in views)
            for key in ("random", "random_applicable", "random_clawback"):
                value = sum(Fraction(row[key + "_num"], row["half_subsets"]) for row in views)
                ans[key] = float(value)
                ans[key + "_fraction"] = str(value)
            ans["greedy_matches_exact_views"] = sum(row["greedy"] == row["exact"] for row in views)
            result.append(ans)
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    with open("results/coverage.csv", newline="") as handle:
        existing = {(r["tag"], r["space"]): r for r in csv.DictReader(handle) if int(r["k"]) == int(r["m"]) // 2}
    rows = []
    for tag, R, names, _, _, _ in wei():
        assert names == json.loads(Path("results", tag + ".json").read_text())["names"]
        rows.extend(evaluate(tag, R, names, existing))
        print(f"Finished {tag}", flush=True)
    assert len(rows) == 12 * len(SPACES) * len(CAPS)
    summaries = aggregate(rows)
    write_csv(ROOT / "views.csv", rows)
    write_csv(ROOT / "aggregate.csv", summaries)
    for row in summaries:
        print(row)


if __name__ == "__main__":
    main()
