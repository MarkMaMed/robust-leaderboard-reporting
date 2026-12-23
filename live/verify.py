#!/usr/bin/env python3
"""Rebuild the matrices and conflicts from rank CSVs and prove the integer optima."""
import argparse
from functools import lru_cache
from itertools import combinations, permutations
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def from_raw(path, tag, space, binary):
    table = pd.read_csv(path)
    criteria = [name for name in table if name.startswith("Rank_")]
    groups = ["DataSet", "op"]
    assert not table.duplicated(groups + ["method"]).any()
    complete = table.groupby(groups)["method"].transform("size") == table["method"].nunique()
    table = table.loc[complete]
    if tag.startswith("genetic"):
        table = table.loc[table["method"] != "CPA"]
    names = sorted(table["method"].unique())
    size = len(names)
    table = table.sort_values(groups + ["method"])
    assert np.all(table["method"].to_numpy().reshape(-1, size) == names)
    scores = table[criteria].to_numpy().reshape(-1, size, len(criteria))
    assert np.isfinite(scores).all()
    cases, _, g = scores.shape
    full = rankdata(scores, method="min", axis=1).sum(axis=0).astype(np.int64)
    basis = np.eye(g, dtype=np.int64)
    if space == "near":
        basis = g * basis + 3
    directions, qualifications = [], []
    for a, b in permutations(range(size), 2):
        gap = full[b] - full[a]
        f = basis @ (4 * gap) - cases * basis.sum(axis=1)
        if max(f) >= 0:
            directions.append((a, b))
            qualifications.append((f, 4 * gap.sum() >= cases * g))
    qualified = np.array([q for _, q in qualifications])
    drops = [()] + list(combinations(range(size), 1)) + list(combinations(range(size), 2))
    present = np.zeros((len(drops), len(directions)), dtype=bool)
    gaps = np.zeros(present.shape, dtype=np.int64)
    input_lines = []
    for i, drop in enumerate(drops):
        kept = [k for k in range(size) if k not in drop]
        ranks = rankdata(scores[:, kept, :], method="min", axis=1).sum(axis=0).astype(np.int64)
        rank_by_index = dict(zip(kept, ranks))
        forms = []
        for j, (a, b) in enumerate(directions):
            if a not in rank_by_index or b not in rank_by_index:
                continue
            present[i, j] = True
            difference = rank_by_index[b] - rank_by_index[a]
            gaps[i, j] = difference.sum()
            h = -(basis @ difference)
            if drop and h.max() >= 0:
                f, _ = qualifications[j]
                forms.append(" ".join(map(str, (j, *f, *h))))
        if drop:
            input_lines.append(f"{i} {g} {len(forms)}")
            input_lines.extend(forms)
    process = subprocess.run([str(binary.resolve())], text=True, check=True, capture_output=True,
                             input="\n".join(input_lines) + "\n")
    seen, risky, edges = set(), set(), set()
    for line in process.stdout.splitlines():
        i, count, *payload = map(int, line.split())
        assert i not in seen and len(payload) >= count and (len(payload) - count) % 2 == 0
        individual = set(payload[:count])
        new_edges = set(zip(payload[count::2], payload[count + 1::2]))
        assert all(a in individual and b in individual and a < b for a, b in new_edges)
        seen.add(i)
        risky.update(individual)
        edges.update(new_edges)
    assert seen == set(range(1, len(drops)))
    return ([tuple(names[i] for i in pair) for pair in directions],
            [tuple(names[i] for i in drop) for drop in drops], qualified, present, gaps, risky, edges)


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def encode(indicators):
    return sum(1 << int(i) for i in np.flatnonzero(indicators))


class IntegerProof:
    def __init__(self, count, edges):
        self.universe = (1 << count) - 1
        self.neighbors = {1 << i: 0 for i in range(count)}
        for a, b in edges:
            self.neighbors[1 << a] |= 1 << b
            self.neighbors[1 << b] |= 1 << a

    @lru_cache(maxsize=20000)
    def partition(self, vertices):
        cliques = []
        while vertices:
            candidates, clique = vertices, 0
            while candidates:
                choice = max(bits(candidates), key=lambda v: (self.neighbors[v] & candidates).bit_count())
                clique |= choice
                vertices ^= choice
                candidates &= self.neighbors[choice]
            cliques.append(clique)
        return tuple(cliques)

    def rule_out(self, requirements):
        """Check if every independent set violates at least one lower quota."""
        nodes = 0

        def visit(vertices, quotas):
            nonlocal nodes
            nodes += 1
            reduced = {}
            for mask, need in quotas:
                if need > 0:
                    mask &= vertices
                    if mask.bit_count() < need:
                        return False
                    reduced[mask] = max(need, reduced.get(mask, 0))
            if not reduced:
                return True
            useful = 0
            for mask in reduced:
                useful |= mask
            isolated = sum(v for v in bits(useful) if not self.neighbors[v] & useful)
            if isolated:
                return visit(useful ^ isolated, [(m, n - (m & isolated).bit_count()) for m, n in reduced.items()])
            cliques = self.partition(useful)
            bounds = [(sum(bool(clique & mask) for clique in cliques) - need, mask, need)
                      for mask, need in reduced.items()]
            tight = sorted(bounds)
            if tight[0][0] < 0:
                return False
            # A fresh partition for a quota can be tighter than restricting the global partition.
            # Starting with the tightest global bounds is a branching heuristic only.
            for _, mask, need in tight[:8]:
                if len(self.partition(mask)) < need:
                    return False
            focus = tight[0][1]
            branch = max(bits(focus), key=lambda v: ((self.neighbors[v] & focus).bit_count(),
                                                    (self.neighbors[v] & useful).bit_count()))
            others = useful ^ branch
            return (visit(others & ~self.neighbors[branch],
                          [(m, n - int(bool(m & branch))) for m, n in reduced.items()])
                    or visit(others, reduced.items()))

        if visit(self.universe, requirements):
            raise AssertionError("An independent set meets every quota")
        return nodes


def verify_cell(raw_path, graph, certificate, binary):
    tag, space = certificate["tag"], certificate["space"]
    directions, drops, qualified, present, gaps, risky, edges = from_raw(raw_path, tag, space, binary)
    index = {pair: i for i, pair in enumerate(directions)}
    graph_risky = [index[tuple(d)] for d in graph["directions"]]
    assert set(graph_risky) == risky
    assert {tuple(sorted((graph_risky[i], graph_risky[j]))) for i, j, *_ in graph["shared_edges"]} == edges
    valid = present & qualified & (gaps > 0)
    verified = {}
    for name, archive in certificate["policies"].items():
        selected = {index[tuple(d)] for d in archive["selected"]}
        assert len(archive["selected"]) == len(selected)
        if name != "all_eligible":
            assert all(i not in selected or j not in selected for i, j in edges)
        active = qualified & np.array([i in selected for i in range(len(directions))])
        missing = (active & ~present).sum(axis=1)
        ties = (active & present & (gaps == 0)).sum(axis=1)
        reversals = (active & present & (gaps < 0)).sum(axis=1)
        remaining = int(active.sum()) - missing - ties - reversals
        worst = int(remaining.argmin())
        observed = dict(
            listed=len(selected), qualified=int(active.sum()), absent=int(missing[worst]),
            ties=int(ties[worst]), reversals=int(reversals[worst]), worst_valid=int(remaining[worst]),
            max_sign_losses=int((ties + reversals).max()), worst_drop=list(drops[worst]),
            worst_drop_count=int((remaining == remaining[worst]).sum()))
        assert observed == {k: archive[k] for k in observed}, (tag, space, name, observed)
        if name == "safe":
            assert selected == set(range(len(directions))) - risky
        verified[name] = observed
    proof = IntegerProof(len(directions), edges)
    masks = {"worst_valid": [encode(row) for row in valid], "qualified": [encode(qualified)],
             "listed": [proof.universe]}
    node_counts = {}
    for name, order in {
        "robust_exact": ("worst_valid", "qualified", "listed"),
        "qualification_exact": ("qualified", "worst_valid", "listed"),
        "size_matched_exact": ("listed", "worst_valid", "qualified"),
    }.items():
        if name == "size_matched_exact":
            assert verified[name]["listed"] == verified["stored_count"]["listed"]
        quotas = []
        node_counts[name] = {}
        for metric in order:
            goal = verified[name][metric]
            rows = [(mask, goal + 1) for mask in masks[metric]]
            node_counts[name][metric] = proof.rule_out(quotas + rows)
            quotas.extend((mask, goal) for mask in masks[metric])
    proof.partition.cache_clear()
    return dict(tag=tag, space=space, releases=len(drops), edges=len(edges), policies=len(verified),
                proof_nodes=node_counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--solutions", required=True, type=Path)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--proof", required=True, type=Path)
    args = parser.parse_args()
    graphs = {(g["tag"], g["space"]): g for g in json.loads((args.results / "one_correction.json").read_text())}
    inputs = {p.stem.replace("_performance_top", "_"): p for p in args.inputs.glob("*_performance_top*.csv")}
    records = []
    for solution in json.loads(args.solutions.read_text()):
        tag, space = solution["tag"], solution["space"]
        record = verify_cell(inputs[tag], graphs[tag, space], solution, args.binary)
        records.append(record)
        print(json.dumps(record), flush=True)
    assert {(r["tag"], r["space"]) for r in records} == graphs.keys() and len(records) == len(graphs) == 24
    summary = dict(
        configurations=len(records),
        releases=sum(r["releases"] for r in records),
        conflict_edges=sum(r["edges"] for r in records),
        policy_view_rows=sum(r["policies"] for r in records),
        upper_bounds=sum(len(stages) for r in records for stages in r["proof_nodes"].values()),
        proof_nodes=sum(sum(stages.values()) for r in records for stages in r["proof_nodes"].values()))
    args.proof.write_text(json.dumps(dict(summary=summary, records=records), indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

