import csv
from itertools import combinations, permutations
from pathlib import Path
import json
import numpy as np

RESULTS = Path("results")


def table(name):
    with (RESULTS / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def upward_failures(loses, model_count):
    reachable = loses.copy()
    for index in range(model_count):
        halves = reachable.reshape(-1, 2, 1 << index)
        halves[:, 0, :] |= halves[:, 1, :]
    return reachable


def can_lose(full, retained, cases, denominator):
    # Maximize the full-roster lead under the constraint that the retained
    # lead is nonpositive. Evaluate feasible axes and crossings of axes.
    qualifies = 4 * full - cases * denominator
    loses = np.any((qualifies >= 0) & (retained <= 0), axis=1)
    for good in np.flatnonzero(qualifies > 0):
        for bad in np.flatnonzero(qualifies < 0):
            first, second = retained[:, good], retained[:, bad]
            # Crossing of retained == 0 on the edge from good to bad.
            crosses = (first > 0) & (second < 0)
            loses |= crosses & (qualifies[bad] * first >= qualifies[good] * second)
    return loses


def calculate(tensor, cases, family):
    criterion_count, model_count, _ = tensor.shape
    ids = np.arange(1 << model_count, dtype=np.int64)
    membership = ((ids[:, None] >> np.arange(model_count)) & 1)
    sizes = membership.sum(1)
    budget = model_count // 2
    at_budget = np.flatnonzero(sizes == budget)
    ascending = np.argsort(tensor.sum((0, 2)), kind="stable")
    top = sum(1 << i for i in map(int, ascending[:budget]))
    if family == "simplex":
        weights = np.eye(criterion_count, dtype=np.int64)
        denominator = 1
    elif family == "near":
        weights = 3 + criterion_count * np.eye(criterion_count, dtype=np.int64)
        denominator = 4 * criterion_count
    else:
        weights = np.ones((1, criterion_count), dtype=np.int64)
        denominator = criterion_count

    conditional = np.zeros(len(ids), dtype=int)
    guaranteed = np.zeros(len(ids), dtype=int)
    eligible = 0
    failing = set()
    axis_failure = set()
    check_count = 0
    below_margin_strict = 0
    eligible_directions = set()
    deletions = np.zeros(3, dtype=int)
    for a, b in permutations(range(model_count), 2):
        impacts = weights @ (tensor[:, b] - tensor[:, a])
        full = impacts.sum(1)
        alive = (membership[:, a] == 1) & (membership[:, b] == 1)
        is_one_withdrawal = alive & (sizes == model_count - 1)
        if not np.any(4 * full >= cases * denominator):
            if family == "uniform" and full[0] > 0:
                below_margin_strict += np.any((membership[is_one_withdrawal] @ impacts.T) < 0)
            continue
        eligible += 1
        eligible_directions.add((a, b))
        check_count += model_count - 2
        retained = membership @ impacts.T
        loses = can_lose(full, retained, cases, denominator) & alive
        can_fail = upward_failures(loses, model_count)
        conditional += ~can_fail
        guaranteed += ~can_fail & alive
        if can_fail[0]:
            failing.add((a, b))
            for distance in range(1, 4):
                deletions[distance - 1] += np.any(loses & (sizes >= model_count - distance))
        if np.any((4 * full >= cases * denominator) & (retained[alive] <= 0)):
            axis_failure.add((a, b))

    largest = conditional[at_budget].max()
    tied = at_budget[conditional[at_budget] == largest]
    optimum_present = at_budget[np.argmax(guaranteed[at_budget])]
    all_feasible = conditional == eligible
    forced = np.count_nonzero(np.all(membership[all_feasible], axis=0))
    return dict(N=eligible, fail=len(failing), one=int(deletions[0]),
                d2=int(deletions[1]), d3=int(deletions[2]), min_anchors=int(sizes[all_feasible].min()),
                forced=int(forced), axes_fail=len(axis_failure), ties=len(tied),
                half=int(largest), conditional_top=int(conditional[top]),
                conditional_random=float(conditional[at_budget].mean()),
                min_cond=int(guaranteed[tied].min()), max_cond=int(guaranteed[tied].max()),
                best=int(guaranteed[optimum_present]), top=int(guaranteed[top]),
                random=float(guaranteed[at_budget].mean()), cond_at_best=int(conditional[optimum_present]),
                check_count=int(check_count), below_margin_strict=int(below_margin_strict),
                eligible_set=eligible_directions, fail_set=failing)


def main():
    paper_audit = table("audit")
    paper_endpoint = {row["tag"]: row for row in table("endpoint")}
    coverage = {(row["tag"], row["space"], int(row["k"])): row for row in table("coverage")}
    rows = []
    for audit in paper_audit:
        tag = audit["tag"]
        cases, model_count = int(audit["n"]), int(audit["m"])
        with np.load(RESULTS / (tag + ".npz")) as measurements:
            tensor = measurements["C"]
        for family in ("simplex", "near", "uniform"):
            item = calculate(tensor, cases, family)
            item["tag"], item["family"] = tag, family
            if family == "simplex":
                for key, csv_key in {"N": "pairs", "fail": "fail", "one": "one", "min_anchors": "opt",
                                     "axes_fail": "axes_fail", "forced": "forced"}.items():
                    assert item[key] == int(audit[csv_key]), (tag, key, item[key], audit[csv_key])
                for key in ("N", "d2", "d3", "half", "min_cond", "max_cond", "best", "top", "random", "cond_at_best"):
                    assert np.isclose(item[key], float(paper_endpoint[tag][key])), (tag, key, item[key], paper_endpoint[tag][key])
                simplex = item
            else:
                assert item["N"] == int(audit[family + "_total"]), (tag, "N", family)
                assert item["fail"] == int(audit[family + "_fail"]), (tag, "fail", family)
                assert item["min_anchors"] == int(audit[family]), (tag, "min_anchors", family)
                if family == "uniform":
                    item["new_mix_fail"] = len((item["eligible_set"] - item["fail_set"]) & simplex["fail_set"])
                    assert item["new_mix_fail"] == int(paper_endpoint[tag]["new"])
            paper_coverage = coverage.get((tag, family, model_count // 2))
            if paper_coverage:
                for key, csv_key in (("half", "optimal"), ("conditional_top", "top"), ("conditional_random", "random")):
                    assert np.isclose(item[key], float(paper_coverage[csv_key])), (tag, family, key)
            rows.append({k: v for k, v in item.items() if not isinstance(v, set)})
        print(tag, "verified", flush=True)

    with (Path(__file__).parent / "recomputed.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=sorted(set().union(*(row.keys() for row in rows))))
        writer.writeheader()
        writer.writerows(rows)
    for family in ("simplex", "near", "uniform"):
        active = [row for row in rows if row["family"] == family and not row["tag"].startswith("ae_")]
        fields = [k for k in active[0] if k not in ("tag", "family")]
        print(family, {key: sum(r[key] for r in active) for key in fields})
    print("single-criterion masks per ties rule:", sum(len(list(combinations(range(6), e))) * (1 << (4 + 2 * e)) for e in range(1, 7)))


if __name__ == "__main__":
    main()

