"""Selective half-budget scaling on strict rank tables."""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path
import json
import math
import resource
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from core import matrix, vertices


N = 128
G = 4
SEED = 93
TAU = Fraction(1, 4)
TIME_LIMIT = 15.0
MAX_SOLVER_ROWS = 150_000
OUT = Path("scaling")


def rank_counts(m, distinct_cases):
    rng = np.random.default_rng(SEED)
    ranks = rng.normal(size=(distinct_cases, G, m)) + 0.5 * rng.normal(size=(1, G, m))
    return matrix(np.repeat(ranks, N // distinct_cases, axis=0))


def make_patterns(counts):
    _, m, _ = counts.shape
    left, right = np.triu_indices(m, 1)
    pairs_by_first = np.searchsorted(left, np.arange(m + 1))
    patterns = {1: Counter(), 2: Counter()}
    eligible = 0
    for a, b in permutations(range(m), 2):
        difference = counts[:, b] - counts[:, a]
        rows = []
        for weight in vertices(difference, N, "simplex", TAU):
            z = weight @ difference
            total = z.sum()
            z[[a, b]] = 0
            assert total > 0
            rows.append((z, total))
        if not rows:
            continue
        eligible += 1
        mandatory = np.flatnonzero(np.logical_or.reduce([z >= total for z, total in rows]))
        mandatory_tuple = tuple(mandatory.tolist())
        patterns[1][mandatory_tuple, ()] += 1

        # Store only one direction's pairs at a time. Singleton edges dominate
        # every stored pair that contains the same method, even across vertices.
        blocked_pairs = np.zeros(len(left), dtype=bool)
        for z, total in rows:
            z[mandatory] = 0
            positive = np.flatnonzero(z > 0)
            if len(positive) < 2:
                continue
            largest = np.partition(z[positive], -2)[-2:]
            if largest.sum() < total:
                continue
            for first in positive[:-1]:
                if z[first] + largest[-1] < total:
                    continue
                start = pairs_by_first[first]
                end = pairs_by_first[first + 1]
                blocked_pairs[start:end] |= z[right[start:end]] >= total - z[first]
        pairs = tuple(np.flatnonzero(blocked_pairs).tolist())
        patterns[2][mandatory_tuple, pairs] += 1
    assert all(sum(groups.values()) == eligible for groups in patterns.values())
    return eligible, patterns, left, right


class PatternModel:
    def __init__(self, groups, left, right, m):
        self.m = m
        self.robust = groups.get(((), ()), 0)
        self.keys = [key for key in groups if key != ((), ())]
        self.weights = np.array([groups[key] for key in self.keys], dtype=np.int64)
        self.ngroups = len(self.keys)
        self.single_lengths = np.fromiter((len(single) for single, _ in self.keys), dtype=np.int64)
        self.pair_lengths = np.fromiter((len(pairs) for _, pairs in self.keys), dtype=np.int64)
        self.single_group = np.repeat(np.arange(self.ngroups), self.single_lengths)
        self.pair_group = np.repeat(np.arange(self.ngroups), self.pair_lengths)
        self.single = np.array([j for single, _ in self.keys for j in single], dtype=np.int64)
        pairs = np.array([j for _, pairs in self.keys for j in pairs], dtype=np.int64)
        self.left = left[pairs]
        self.right = right[pairs]
        self.single_incidence = self.single_group * m + self.single
        self.left_incidence = self.pair_group * m + self.left
        self.right_incidence = self.pair_group * m + self.right

    def uncovered(self, selection):
        single = ~selection[self.single]
        pair = ~(selection[self.left] | selection[self.right])
        unmet = np.bincount(self.single_group[single], minlength=self.ngroups)
        unmet += np.bincount(self.pair_group[pair], minlength=self.ngroups)
        return single, pair, unmet

    def score(self, selection):
        _, _, unmet = self.uncovered(selection)
        return int(self.robust + self.weights[unmet == 0].sum())

    def greedy(self, budget):
        selected = np.zeros(self.m, dtype=bool)
        for _ in range(budget):
            single, pair, unmet = self.uncovered(selected)
            incidence = np.concatenate(
                (self.single_incidence[single], self.left_incidence[pair], self.right_incidence[pair])
            )
            hits = np.bincount(incidence, minlength=self.ngroups * self.m)
            hits = hits.reshape(self.ngroups, self.m)
            repaired = (hits == unmet[:, None]) & (unmet[:, None] > 0)
            gain = self.weights @ repaired
            gain[selected] = -1
            selected[gain.argmax()] = True
        return selected

    def analytic_bound(self, budget):
        # One anchor per disjoint obstruction is necessary for certification.
        # Fractional credit per endpoint therefore majorizes each direction.
        coefficients = [Fraction(0) for _ in range(self.m)]
        starts = np.insert(self.pair_lengths.cumsum(), 0, 0)
        for group, ((single, _), weight) in enumerate(zip(self.keys, self.weights)):
            used = set(single)
            blocks = len(used)
            for k in range(starts[group], starts[group + 1]):
                a = int(self.left[k])
                b = int(self.right[k])
                if a not in used and b not in used:
                    used.update((a, b))
                    blocks += 1
            if blocks > budget:
                continue
            assert blocks > 0
            share = Fraction(int(weight), blocks)
            for j in used:
                coefficients[j] += share
        return self.robust + math.floor(sum(sorted(coefficients, reverse=True)[:budget]))

    def solve(self, budget, heuristic_score):
        if not self.ngroups:
            return None, self.robust, "trivial", 0, 0, 0.0

        # If large, solve a relaxation formed by always keeping the singletons
        # and keeping a common fraction of each group's distinct pairs.
        single_rows = len(self.single)
        pair_rows = len(self.left)
        kept = np.arange(pair_rows, dtype=np.int64)
        if single_rows + pair_rows > MAX_SOLVER_ROWS and pair_rows:
            allowance = max(0, MAX_SOLVER_ROWS - single_rows)
            stops = self.pair_lengths.cumsum()
            starts = stops - self.pair_lengths
            take = (self.pair_lengths * allowance) // pair_rows
            kept = kept[kept - starts[self.pair_group] < take[self.pair_group]]

        ncols = self.m + self.ngroups
        nrows = single_rows + len(kept)
        singles = np.arange(single_rows)
        pairs = np.arange(single_rows, nrows)
        anchors = np.arange(self.m)
        switches = self.m + np.arange(self.ngroups)
        row = np.concatenate((singles, singles, pairs, pairs, pairs,
                              np.full(self.m, nrows), np.full(self.ngroups, nrows + 1)))
        col = np.concatenate((self.single, self.m + self.single_group, self.left[kept],
                              self.right[kept], self.m + self.pair_group[kept], anchors, switches))
        data = np.concatenate((np.ones(len(singles)), -np.ones(len(singles)), np.ones(len(pairs)),
                               np.ones(len(pairs)), -np.ones(len(pairs)), np.ones(self.m), self.weights))
        lhs = np.r_[np.zeros(nrows), -np.inf, heuristic_score - self.robust]
        rhs = np.r_[np.full(nrows, np.inf), budget, np.inf]
        system = coo_matrix((data, (row, col)), shape=(nrows + 2, ncols)).tocsc()

        start = time.perf_counter()
        result = milp(
            np.r_[np.zeros(self.m), -self.weights],
            integrality=np.ones(ncols), bounds=Bounds(0, 1),
            constraints=LinearConstraint(system, lhs, rhs),
            options={"time_limit": TIME_LIMIT, "mip_rel_gap": 0.0, "threads": 1},
        )
        duration = time.perf_counter() - start
        bound = getattr(result, "mip_dual_bound", None)
        if bound is not None and np.isfinite(bound):
            # The objective is integer. Allow a small tolerance before flooring.
            bound = self.robust + math.floor(-bound + 1e-6)
        else:
            bound = None
        incumbent = None
        if result.x is not None:
            x = result.x[:self.m]
            if np.max(np.abs(x - np.rint(x))) <= 1e-5:
                selected = np.rint(x).astype(bool)
                if int(selected.sum()) <= budget:
                    # The coverage objective is monotone.
                    selected[np.flatnonzero(~selected)[:budget - selected.sum()]] = True
                    incumbent = selected
        return incumbent, bound, int(result.status), single_rows, len(kept), duration


def direct_vertex_rows(difference):
    # Derive the clipped axis and crossing-edge rows directly. No gcd
    # reduction is needed because only the signs of integer sums matter here.
    excess = TAU.denominator * difference.sum(axis=1) - TAU.numerator * N
    if not (excess >= 0).any():
        return None
    rows = list(difference[excess >= 0])
    for i in np.flatnonzero(excess > 0):
        for j in np.flatnonzero(excess < 0):
            rows.append(excess[i] * difference[j] - excess[j] * difference[i])
    return np.stack(rows)


def direct_score(counts, selected, cap):
    # Independent integer check on each eligible vertex, with the endpoints
    # always retained, using the largest allowed loss.
    _, m, _ = counts.shape
    removed = ~selected
    eligible = certified = 0
    for a, b in permutations(range(m), 2):
        difference = counts[:, b] - counts[:, a]
        z = direct_vertex_rows(difference)
        if z is None:
            continue
        eligible += 1
        allowed = removed.copy()
        allowed[[a, b]] = False
        loss = np.where(allowed, np.maximum(z, 0), 0)
        biggest = np.partition(loss, -cap, axis=1)[:, -cap:].sum(axis=1)
        certified += int((z.sum(axis=1) > biggest).all())
    return eligible, certified


def exhaustive_check(counts, eligible, models):
    _, m, _ = counts.shape
    positions = np.arange(m, dtype=np.int64)
    all_masks = np.arange(1 << m, dtype=np.int64)
    anchors = (all_masks[:, None] & (1 << positions)) != 0
    expected = {1: np.zeros(len(anchors), dtype=np.int64),
                2: np.zeros(len(anchors), dtype=np.int64)}
    eligible_direct = 0
    survivors = {}
    for cap in (1, 2):
        drops = list(combinations(positions, cap))
        rosters = np.ones((len(drops), m), dtype=np.int64)
        for j, drop in enumerate(drops):
            rosters[j, list(drop)] = 0
        survivors[cap] = rosters
    for a, b in permutations(range(m), 2):
        difference = counts[:, b] - counts[:, a]
        z = direct_vertex_rows(difference)
        if z is None:
            continue
        eligible_direct += 1
        ok = np.ones(len(anchors), dtype=bool)
        for cap in (1, 2):
            rosters = survivors[cap]
            bad = (rosters[:, a] == 1) & (rosters[:, b] == 1) & (rosters @ z.T <= 0).any(1)
            ok &= (anchors @ (1 - rosters[bad]).T > 0).all(axis=1)
            expected[cap] += ok
    assert eligible_direct == eligible
    optimum = {}
    for cap in (1, 2):
        actual = np.array([models[cap].score(selection) for selection in anchors])
        assert np.array_equal(actual, expected[cap])
        optimum[cap] = int(expected[cap][anchors.sum(1) == m // 2].max())
    return {"all_masks": len(anchors), "optimum": optimum}


def analyze(m, distinct_cases):
    counts = rank_counts(m, distinct_cases)
    start = time.perf_counter()
    eligible, patterns, left, right = make_patterns(counts)
    models = {cap: PatternModel(patterns[cap], left, right, m) for cap in (1, 2)}
    build_seconds = time.perf_counter() - start
    brute = exhaustive_check(counts, eligible, models) if m == 10 else None
    if brute is not None:
        print(json.dumps({"m": m, "distinct_cases": distinct_cases,
                          "vulnerable": {cap: eligible - model.robust for cap, model in models.items()},
                          **brute}), flush=True)
    budget = m // 2
    top = np.zeros(m, dtype=bool)
    top[np.argsort(counts.sum((0, 2)), kind="stable")[:budget]] = True
    rows = []
    for cap, model in models.items():
        start = time.perf_counter()
        greedy = model.greedy(budget)
        greedy_seconds = time.perf_counter() - start
        top_score, greedy_score = model.score(top), model.score(greedy)
        start = time.perf_counter()
        analytic = min(eligible, model.analytic_bound(budget))
        bound_seconds = time.perf_counter() - start
        x, dual, status, solver_single, solver_pair, solve_seconds = model.solve(
            budget, max(top_score, greedy_score)
        )
        candidates = {"top": top, "greedy": greedy}
        if x is not None:
            candidates["milp"] = x
        start = time.perf_counter()
        scores = {}
        for source, selection in candidates.items():
            assert int(selection.sum()) == budget
            denominator, score = direct_score(counts, selection, cap)
            assert denominator == eligible and score == model.score(selection)
            scores[source] = score
        verification_seconds = time.perf_counter() - start
        incumbent_source = max(scores, key=scores.get)
        incumbent = scores[incumbent_source]
        bound = min(analytic, dual) if dual is not None else analytic
        assert bound >= incumbent
        if brute is not None:
            assert incumbent == bound == brute["optimum"][cap]
        row = dict(seed=SEED, n=N, distinct_cases=distinct_cases, g=G, m=m, budget=budget, cap=cap, eligible=eligible,
                   robust=model.robust, distinct_vulnerable_patterns=model.ngroups,
                   single_rows=len(model.single), pair_rows=len(model.left),
                   solver_single_rows=solver_single, solver_pair_rows=solver_pair,
                   solver_relaxed=solver_pair < len(model.left), top=top_score, greedy=greedy_score,
                   highs_feasible=scores.get("milp"), incumbent=incumbent, upper_bound=bound,
                   analytic_upper_bound=analytic, solver_upper_bound=dual, solver_status=status,
                   build_seconds=build_seconds, greedy_seconds=greedy_seconds,
                   analytic_bound_seconds=bound_seconds, solve_seconds=solve_seconds,
                   verification_seconds=verification_seconds,
                   peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                   incumbent_source=incumbent_source,
                   incumbent_set=np.flatnonzero(candidates[incumbent_source]).tolist())
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--correlated", action="store_true")
    args = parser.parse_args()
    distinct_cases = 4 if args.correlated else N
    output = OUT / ("preliminary_correlated_results.json" if args.correlated else "results.json")
    all_rows = []
    for size in ((10, 32) if args.correlated else (10, 32, 64, 128)):
        all_rows.extend(analyze(size, distinct_cases))
        output.write_text(json.dumps(all_rows, indent=2) + "\n")

