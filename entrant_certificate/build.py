"""Compile a certificate from the frozen shared entrant edge and list records."""

from argparse import ArgumentParser
from csv import DictReader
from functools import lru_cache
from gzip import GzipFile, open as gzip_open
from json import dumps, load
from math import gcd, lcm
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from scipy.optimize import linprog

from check import (
    LISTS, SPACES, TAGS, check_upper, nonedge_contexts, raw_ranks, require,
    separates, vertices, view_model,
)


def trace_for(size, graph, target):
    """Persist the rejected include/exclude search and its supporting edges."""
    adjacent = [0] * size
    for p, q in graph:
        adjacent[p] |= 1 << q
        adjacent[q] |= 1 << p
    trace = []
    support = set()

    def append(forced, opcode, *args):
        trace.append([forced, opcode, *args])
        return len(trace) - 1

    def include_edges(v, neighbors):
        for other in vertices(neighbors):
            support.add((min(v, other), max(v, other)))

    @lru_cache(None)
    def prove(left, needed):
        forced = []
        while left.bit_count() >= needed > 0:
            isolated = []
            for v in vertices(left):
                neighbors = left & adjacent[v]
                if neighbors.bit_count() == 1:
                    include_edges(v, neighbors)
                    forced.append(v)
                    left &= ~((1 << v) | neighbors)
                    needed -= 1
                    break
                if not neighbors:
                    isolated.append(v)
            else:
                if not isolated:
                    break
                forced.extend(isolated)
                for v in isolated:
                    left ^= 1 << v
                needed -= len(isolated)
        require(needed > 0, "Claimed optimum admits an improvement")
        if left.bit_count() < needed:
            return append(forced, 0)

        cover = []
        rest = left
        for _ in range(needed - 1):
            pool = rest
            clique = []
            while pool:
                v = max(vertices(pool), key=lambda k: (pool & adjacent[k]).bit_count())
                rest ^= 1 << v
                clique.append(v)
                pool &= adjacent[v]
            cover.append(clique)
            if not rest:
                for group in cover:
                    support.update((min(p, q), max(p, q))
                                   for i, p in enumerate(group) for q in group[i+1:])
                return append(forced, 1, cover)
        v = max(vertices(left), key=lambda k: (left & adjacent[k]).bit_count())
        neighbors = adjacent[v] & left
        include_edges(v, neighbors)
        rest = left ^ (1 << v)
        yes = prove(rest & ~neighbors, needed - 1)
        no = prove(rest, needed)
        return append(forced, 2, v, yes, no)

    root = prove((1 << size) - 1, target)
    require(root == len(trace) - 1, "Incorrect root node")
    check_upper(size, support, target, trace)
    return trace, sorted(support)


def integer_proposal(forms):
    """Use a numerical LP only to propose a nonnegative integer separator."""
    scale = np.maximum(np.abs(forms).max(axis=1), 1)
    normal = forms / scale[:, None]
    rows, criteria = forms.shape
    solution = linprog(
        [0] * rows + [-1],
        A_ub=np.column_stack((normal.T, np.ones(criteria))),
        b_ub=np.zeros(criteria),
        A_eq=[[1] * rows + [0]],
        b_eq=[1],
        bounds=[(0, None)] * rows + [(None, None)],
        method="highs",
    )
    require(solution.success and np.isfinite(solution.x).all(), "Could not propose a separator")
    raw = np.maximum(0, solution.x[:-1] / scale)
    require(raw.max() > 0, "Empty proposed separator")
    scaled = raw / raw.max()
    for power in range(1, 27):
        coefficients = [int(round(value * (1 << power))) for value in scaled]
        if separates(forms, coefficients):
            divisor = gcd(*coefficients)
            return [k // divisor for k in coefficients]

    # Convert the binary floating proposal to exact integers if small
    # multipliers could not be found. The checker never reads floating data.
    ratios = [float(value).as_integer_ratio() for value in raw]
    den = lcm(*(q for _, q in ratios))
    coefficients = [p * (den // q) for p, q in ratios]
    divisor = gcd(*coefficients)
    coefficients = [k // divisor for k in coefficients]
    require(separates(forms, coefficients), "Numerical proposal failed exact verification")
    return coefficients


def archived_lists(record, space, tag, extra, baseline, maxind):
    for policy, mode in LISTS:
        shared = record["results"][policy]
        if mode == "shared":
            graph = {(p, q): [p, q, drop, weight, sums] for p, q, drop, weight, sums in shared["witnesses"]}
            selected = shared["chosen"]
            expected = shared["one"]
        else:
            graph = {(p, q): [p, q, drop, weight, None]
                     for p, q, drop, weight, _ in shared["witnesses"]}
            graph.update({(p, q): [p, q, drop, weight, None]
                          for p, q, drop, weight in extra[f"{tag}.{space}"][policy]})
            selected, _, _ = maxind(len(record["pairs"]), sorted(graph))
            expected = int(baseline[tag, space, policy]["relaxed_one"])
        require(len(selected) == expected, "List size disagrees with the frozen reported result")
        yield policy, mode, sorted(selected), graph


def build_record(source, ranks, names, tag, space, extra, baseline, maxind):
    pairs, model = view_model(ranks, names, space)
    require((source["tag"], source["space"], source["names"], source["pairs"]) ==
            (tag, space, names, pairs), "Source record disagrees with raw ranking orders")
    lists = []
    witnesses = []
    by_value = {}
    for policy, mode, selected, graph in archived_lists(source, space, tag, extra, baseline, maxind):
        start = monotonic()
        trace, cited = trace_for(len(pairs), graph, len(selected) + 1)
        supporting = []
        for pair in cited:
            witness = graph[pair]
            key = dumps(witness, separators=(",", ":"))
            if key not in by_value:
                by_value[key] = len(witnesses)
                witnesses.append(witness)
            supporting.append(by_value[key])
        excluded = [
            [*context, *integer_proposal(forms)]
            for context, forms in nonedge_contexts(selected, pairs, model, space, policy, mode)
            if forms is not None
        ]
        lists.append(dict(policy=policy, mode=mode, selected=selected, edges=supporting,
                          upper=trace, exclude=excluded))
        print(tag, space, policy, mode, len(selected), len(cited), len(trace),
              len(excluded), f"{monotonic()-start:.2f} s", flush=True)
    return dict(tag=tag, space=space, names=names, directions=pairs, lists=lists, witnesses=witnesses)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tags", nargs="+", choices=TAGS, default=TAGS)
    parser.add_argument("--spaces", nargs="+", choices=SPACES, default=SPACES)
    args = parser.parse_args()
    sys.path.insert(0, str(args.bundle / "src"))
    from one_correction import maxind

    args.output.mkdir(exist_ok=True, parents=True)
    records = args.bundle / "entrant"
    with gzip_open(records / "relaxed_only_edges.json.gz", "rt", encoding="utf-8") as stream:
        extra = load(stream)
    with (records / "relaxed_views.csv").open(encoding="utf-8") as stream:
        baseline = {(r["tag"], r["space"], r["policy"]): r for r in DictReader(stream)}
    for tag in args.tags:
        base, count = tag.rsplit("_", 1)
        ranks, names, _ = raw_ranks(args.inputs / f"{base}_performance_top{count}.csv", tag)
        for space in args.spaces:
            name = f"{tag}.{space}.json.gz"
            with gzip_open(records / name, "rt", encoding="utf-8") as stream:
                data = load(stream)
            proof = build_record(data, ranks, names, tag, space, extra, baseline, maxind)
            with (args.output / name).open("wb") as base:
                with GzipFile(filename="", fileobj=base, mode="wb", mtime=0) as encoded:
                    encoded.write(dumps(proof, separators=(",", ":")).encode("utf-8"))


if __name__ == "__main__":
    main()
