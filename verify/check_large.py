import csv
import itertools as it

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.stats import rankdata

from check import read_csv, write_csv


def solve(a, b, optional):
    """Maximize the number omitted within the optional model positions."""
    result = milp(-np.ones(len(optional)), integrality=np.ones(len(optional)),
                  bounds=Bounds(0, 1), constraints=LinearConstraint(a, -np.inf, b),
                  options={"time_limit": 15, "mip_rel_gap": 0.0})
    assert result.status == 0, result
    x = np.rint(result.x).astype(int)
    assert (a @ x <= b).all()
    return x


def size_verify(tag, offset, archived):
    with open(f"inputs/bb/{tag}.tsv", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        next(reader)
        source = list(reader)
    first_by_name = {}
    for row in source:
        first_by_name.setdefault(row[1], row[offset:])
    names = sorted(first_by_name)
    scores = np.array([first_by_name[name] for name in names], dtype=float).T
    assert np.isfinite(scores).all()
    n, m = scores.shape
    ranks = rankdata(-scores, method="min", axis=1).astype(int).sum(axis=0)
    a, b = np.where(4 * (ranks[None, :] - ranks[:, None]) >= n)
    lead = ranks[b] - ranks[a]
    wins = (scores[:, :, None] < scores[:, None, :]).sum(axis=0)
    contrib = wins[b] - wins[a]
    assert np.array_equal(contrib.sum(axis=1), lead)
    damage = np.maximum(contrib, 0)
    damage[np.arange(len(a)), a] = 0
    damage[np.arange(len(a)), b] = 0

    def direct_fail(drop):
        keep = np.ones(m, dtype=bool)
        keep[list(drop)] = False
        ranks = np.zeros(m, dtype=int)
        ranks[keep] = rankdata(-scores[:, keep], method="min", axis=1).astype(int).sum(axis=0)
        return np.any(keep[a] & keep[b] & (ranks[b] <= ranks[a]))

    forced = np.array([direct_fail((i,)) for i in range(m)])
    assert np.array_equal(forced, (damage >= lead[:, None]).any(axis=0))
    optional = np.flatnonzero(~forced)
    graph = []
    for i, j in it.combinations(range(len(optional)), 2):
        u, v = optional[[i, j]]
        has_edge = direct_fail((u, v))
        assert has_edge == bool((damage[:, u] + damage[:, v] >= lead).any())
        if has_edge:
            graph.append((i, j))
    graph_rows = np.repeat(np.arange(len(graph)), 2)
    graph_cols = np.asarray(graph).ravel()
    graph_matrix = coo_matrix((np.ones(len(graph_rows), dtype=int), (graph_rows, graph_cols)),
                              shape=(len(graph), len(optional))).tocsc()
    graph_rhs = np.ones(len(graph), dtype=int)
    opt2 = solve(graph_matrix, graph_rhs, optional)
    optall = solve(damage[:, optional], lead - 1, optional)

    def feasible(omitted, cap):
        harm = damage[:, omitted]
        if cap == 2:
            harm = np.sort(harm, axis=1)[:, -2:]
        return (harm.sum(axis=1) < lead).all()

    row = dict(tag=tag, raw=len(source), m=m, n=n, eligible=len(a),
               vulnerable_unlimited=int((damage.sum(axis=1) >= lead).sum()),
               forced=forced.sum(), edges=len(graph), optional_pairs=len(optional) * (len(optional) - 1) // 2)

    row.update(exhaustive_two_feasible="", exhaustive_all_feasible="", exhaustive_two_only="")
    if len(optional) <= 12:
        kept_cap = kept_all = 0
        for flags in it.product((False, True), repeat=len(optional)):
            mask = np.asarray(flags, dtype=bool)
            if (graph_matrix @ mask <= graph_rhs).all():
                omitted = optional[mask]
                kept_cap += 1
                kept_all += int(feasible(omitted, 0))
        row.update(exhaustive_two_feasible=kept_cap, exhaustive_all_feasible=kept_all,
                   exhaustive_two_only=kept_cap - kept_all)
    for cap, solution, label in ((2, opt2, "two"), (0, optall, "all")):
        previous = archived[tag, str(cap)]
        incumbent = set(previous["anchors"].split("|"))
        assert incumbent <= set(names)
        assert feasible(np.array([i for i, name in enumerate(names) if name not in incumbent], dtype=int), cap)
        assert feasible(optional[solution > 0], cap)
        optimum = m - solution.sum()
        assert int(previous["status"]) == 0 and int(previous["ub"]) == optimum
        assert int(round(float(previous["lb"]))) == optimum
        for generated, stored in (("raw", "raw"), ("m", "m"), ("n", "n"), ("eligible", "eligible"),
                                  ("vulnerable_unlimited", "vulnerable"), ("forced", "forced"), ("edges", "edges")):
            assert row[generated] == int(previous[stored])
        row[label] = optimum
        row[label + "_saved_valid"] = True
    return row


def main():
    old = {(r["tag"], r["cap"]): r for r in read_csv("results/large.csv")}
    rows = []
    for tag, offset in (("bbh", 6), ("mmlu", 4), ("openllm", 3)):
        row = size_verify(tag, offset, old)
        print(row, flush=True)
        rows.append(row)
    write_csv("large.csv", rows)


if __name__ == "__main__":
    main()

