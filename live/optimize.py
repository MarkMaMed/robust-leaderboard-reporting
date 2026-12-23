#!/usr/bin/env python3
"""Optimize worst-release equal-weight coverage over the common-weight conflict graphs."""
import argparse
import csv
from dataclasses import dataclass
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack


@dataclass
class View:
    tag: str
    space: str
    names: list
    directions: list
    drops: list
    qualified: np.ndarray
    present: np.ndarray
    live: np.ndarray
    valid: np.ndarray
    edges: list
    stored: np.ndarray
    safe: np.ndarray
    equal_stored: np.ndarray


def load_views(results):
    graphs = json.loads((results / "one_correction.json").read_text())
    applicability = json.loads((results / "applicable.json").read_text())
    equal = {(a["tag"], a["space"]): a["claims"]["equal"] for a in applicability}
    for graph in graphs:
        tag, space = graph["tag"], graph["space"]
        meta = json.loads((results / (tag + ".json")).read_text())
        names = meta["names"]
        cases = meta["summary"]["n"]
        with np.load(results / (tag + ".npz")) as archive:
            counts = archive["C"].astype(np.int64)
        criteria, size, _ = counts.shape
        pairs = np.array(list(permutations(range(size), 2)))
        a, b = pairs.T
        contributions = counts[:, b, :] - counts[:, a, :]
        full = contributions.sum(axis=2)
        vertices = np.eye(criteria, dtype=np.int64)
        if space == "near":
            vertices = criteria * vertices + 3
        eligible = (4 * (vertices @ full) >= cases * vertices.sum(axis=1, keepdims=True)).any(axis=0)
        pairs, contributions, full = pairs[eligible], contributions[:, eligible], full[:, eligible]
        directions = [(names[a], names[b]) for a, b in pairs]
        indices = {pair: i for i, pair in enumerate(directions)}
        risk = [indices[tuple(d)] for d in graph["directions"]]
        edges = [(risk[i], risk[j]) for i, j, *_ in graph["shared_edges"]]
        drops = [()] + list(combinations(range(size), 1)) + list(combinations(range(size), 2))
        qualified = 4 * full.sum(axis=0) >= criteria * cases
        present = np.array([~np.isin(pairs, drop).any(axis=1) for drop in drops])
        live = np.array([(full - contributions[:, :, drop].sum(axis=2)).sum(axis=0) for drop in drops])
        valid = present & qualified & (live > 0)
        blocked = set(map(tuple, graph["exclude"]))
        safe = np.ones(len(directions), dtype=bool)
        safe[risk] = False
        equal_selected = set(map(tuple, equal[tag, space]))
        yield View(tag, space, names, directions, drops, qualified, present, live, valid, edges,
                   np.array([d not in blocked for d in directions]), safe,
                   np.array([d in equal_selected for d in directions]))


def greedy(view, policy):
    n = len(view.directions)
    neighbors = [set() for _ in range(n)]
    for i, j in view.edges:
        neighbors[i].add(j)
        neighbors[j].add(i)
    remaining = set(range(n))
    selected = np.zeros(n, dtype=bool)
    counts = np.zeros(len(view.drops), dtype=np.int64)
    while remaining:
        def priority(i):
            degree = len(neighbors[i] & remaining)
            if policy == "count_greedy":
                return -degree, -i
            if policy == "qualification_greedy":
                return int(view.qualified[i]), -degree, -i
            after = counts + view.valid[:, i]
            return int(after.min()), int(after.sum()), -degree, -i

        chosen = max(remaining, key=priority)
        selected[chosen] = True
        counts += view.valid[:, chosen]
        remaining -= {chosen} | neighbors[chosen]
    return selected


def report(view, selected, require_feasible=True):
    if require_feasible:
        assert all(not (selected[i] and selected[j]) for i, j in view.edges)
    active = view.qualified & selected
    valid = view.valid @ selected.astype(np.int64)
    worst = int(valid.argmin())
    absent = int((active & ~view.present[worst]).sum())
    ties = int((active & view.present[worst] & (view.live[worst] == 0)).sum())
    reversals = int((active & view.present[worst] & (view.live[worst] < 0)).sum())
    possible_losses = ((active & view.present) & (view.live <= 0)).sum(axis=1)
    if require_feasible:
        assert possible_losses.max() <= 1
    assert int(active.sum()) - absent - ties - reversals == valid[worst]
    return dict(listed=int(selected.sum()), qualified=int(active.sum()), absent=absent, ties=ties,
                reversals=reversals, worst_valid=int(valid[worst]), max_sign_losses=int(possible_losses.max()),
                worst_drop=[view.names[i] for i in view.drops[worst]],
                worst_drop_count=int((valid == valid[worst]).sum()))


def solve(view, match_qualification=False, match_size=False):
    n = len(view.directions)
    rows = np.repeat(np.arange(len(view.edges)), 2)
    columns = np.array(view.edges, dtype=int).reshape(-1)
    conflicts = csr_matrix((np.ones(len(columns)), (rows, columns)), shape=(len(view.edges), n + 1))
    # x selects directions and z is a guaranteed valid count in every release.
    release = csr_matrix(np.column_stack([-view.valid.astype(int), np.ones(len(view.drops), dtype=int)]))
    objectives = {
        "worst_valid": np.r_[np.zeros(n, dtype=int), 1],
        "qualified": np.r_[view.qualified.astype(int), 0],
        "listed": np.r_[np.ones(n, dtype=int), 0],
    }
    matrix = vstack([conflicts, release], format="csr")
    hi = np.r_[np.ones(len(view.edges)), np.zeros(len(view.drops))]
    lo = np.full(len(hi), -np.inf)
    stages = []
    if match_size:
        goal = objectives["listed"]
        total = int(view.stored.sum())
        matrix = vstack([matrix, csr_matrix(goal[None])], format="csr")
        lo, hi = np.r_[lo, total], np.r_[hi, total]
    order = ("qualified", "worst_valid", "listed") if match_qualification else ("worst_valid", "qualified", "listed")
    for objective in order:
        goal = objectives[objective]
        optimum = milp(c=-goal, integrality=np.ones(n+1),
                       bounds=Bounds(lb=np.zeros(n+1), ub=np.r_[np.ones(n), int(view.qualified.sum())]),
                       constraints=LinearConstraint(matrix, lb=lo, ub=hi),
                       options={"mip_rel_gap": 0})
        if not optimum.success:
            raise RuntimeError(optimum.message)
        x = np.rint(optimum.x).astype(np.int64)
        value = int(goal @ x)
        assert np.all(matrix @ x <= hi) and np.all(matrix @ x >= lo)
        assert abs(optimum.fun + value) < 1e-6 and abs(optimum.mip_dual_bound + value) < 1e-6
        stages.append(dict(objective=objective, value=value, nodes=int(optimum.mip_node_count)))
        matrix = vstack([matrix, csr_matrix(goal[None])], format="csr")
        lo, hi = np.r_[lo, value], np.r_[hi, value]
    selected = x[:n].astype(bool)
    audit = report(view, selected)
    for stage in stages:
        assert audit[stage["objective"]] == stage["value"]
    return selected, stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    certificate, table, totals = [], [], {}
    for view in load_views(args.results):
        policies = {
            "all_eligible": np.ones(len(view.directions), dtype=bool),
            "safe": view.safe,
            "stored_count": view.stored,
            "stored_equal_coverage": view.equal_stored,
        }
        for policy in ("count_greedy", "qualification_greedy", "valid_greedy"):
            policies[policy] = greedy(view, policy)
        policies["robust_exact"], robust_proof = solve(view, match_qualification=False)
        policies["qualification_exact"], qualification_proof = solve(view, match_qualification=True)
        policies["size_matched_exact"], size_proof = solve(view, match_size=True)
        assert (view.qualified & policies["qualification_exact"]).sum() == (view.qualified & view.equal_stored).sum()
        evidence = dict(tag=view.tag, space=view.space, policies={}, stages={
            "robust_exact": robust_proof, "qualification_exact": qualification_proof, "size_matched_exact": size_proof})
        for name, selected in policies.items():
            summary = report(view, selected, require_feasible=(name != "all_eligible"))
            evidence["policies"][name] = dict(**summary, selected=[d for d, pick in zip(view.directions, selected) if pick])
            table.append(dict(tag=view.tag, space=view.space, policy=name, **summary))
            key = (view.space, name)
            totals.setdefault(key, {k: 0 for k in ("listed", "qualified", "absent", "ties", "reversals", "worst_valid", "max_sign_losses")})
            for metric in totals[key]:
                totals[key][metric] += summary[metric]
        certificate.append(evidence)
        print(view.tag, view.space, {p: evidence["policies"][p]["worst_valid"] for p in policies}, flush=True)
    (args.output / "solutions.json").write_text(json.dumps(certificate, indent=2) + "\n")
    for filename, rows in (("views.csv", table), ("totals.csv", [
        dict(space=space, policy=policy, **metrics) for (space, policy), metrics in totals.items()
    ])):
        with (args.output / filename).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print((args.output / "totals.csv").read_text(), end="")


if __name__ == "__main__":
    main()

