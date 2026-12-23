"""One-loss lists under entrants that tie a surviving incumbent everywhere."""

from argparse import ArgumentParser
from collections import Counter
from csv import DictReader, DictWriter
from gzip import GzipFile, open as gzip_open
from itertools import combinations, permutations
from json import dumps, load
from math import gcd
from pathlib import Path
from subprocess import run
import sys
from time import monotonic

import numpy as np


TAGS = tuple(
    f"{family}_{size}"
    for family in (
        "cellular_iid", "cellular_ood", "chemical_combo",
        "chemical_single", "genetic_combo", "genetic_single",
    )
    for size in (100, 5000)
)
SPACES = ("simplex", "near")
POLICIES = ("addition", "both")
MODES = ("shared", "separate")
FIELDS = (
    "tag", "space", "policy", "mode", "eligible", "zero", "one", "upper",
    "edges", "greedy", "search_nodes",
)


def preserving_vertices(size):
    """The simplex vertices in homogeneous generating coordinates."""
    full = (1 << size) - 1
    return [
        (tuple(int(i == j) for j in range(size)), full ^ (1 << i)) for i in range(size)
    ]


def criterion_weight(vector, W):
    """Convert generating coordinates to exact homogeneous criterion weights."""
    weight = tuple(sum(x * y for x, y in zip(vector, column)) for column in W.T.tolist())
    divisor = gcd(*weight)
    return [x // divisor for x in weight]


def read_view(bundle, tag):
    with (bundle / "results" / f"{tag}.json").open(encoding="utf-8") as source:
        meta = load(source)
    with np.load(bundle / "results" / f"{tag}.npz") as source:
        counts = source["C"]
    n = meta["summary"]["n"]
    names = meta["names"]
    g, m, k = counts.shape
    if m != k or m != len(names) or g != len(meta["criteria"]):
        raise ValueError(f"{tag}: wrong tensor dimensions")
    if counts.dtype != np.int64 or counts.min() < 0 or np.any(counts + counts.swapaxes(1, 2) > n):
        raise ValueError(f"{tag}: invalid strict-win counts")
    if np.any(np.diagonal(counts, axis1=1, axis2=2)) or not 20 * g * m * n < 2**62:
        raise ValueError(f"{tag}: unsupported tensor counts")
    return n, names, counts


def graphs(tag, space, n, names, counts, clip, domain):
    g, m, _ = counts.shape
    W = domain(g, space)
    pairs = np.asarray(list(permutations(range(m), 2)))
    a, b = pairs.T
    # Per-direction effect of one member being present as a comparator,
    # in generating coordinates for this weight domain.
    raw = (counts[:, b, :] - counts[:, a, :]).transpose(1, 2, 0)
    contribution = raw @ W.T
    original = contribution.sum(axis=1)
    qualified = 4 * original - n * W.sum(axis=1)
    keep = qualified.max(axis=1) >= 0
    pairs = pairs[keep]
    contribution = contribution[keep]
    original = original[keep]
    qualified = qualified[keep].tolist()

    basis = preserving_vertices(g)
    first = [clip(basis, form, 1 << g) for form in qualified]
    addition = {mode: {} for mode in MODES}
    both = {mode: {} for mode in MODES}
    zero = {key: set() for key in POLICIES}
    shared_template = np.empty(len(pairs), dtype=np.int64)
    stats = Counter()
    for drop in range(-1, m):
        policy = "addition" if drop == -1 else "both"
        targets = addition if drop == -1 else both
        survivor = original if drop == -1 else original - contribution[:, drop]
        live = np.flatnonzero(np.all(pairs != drop, axis=1)).tolist()
        # The direction's second endpoint is always a valid template when
        # it survives and gives the smallest gap criterion by criterion.
        worst_template = pairs[:, 1]
        worst = survivor + contribution[np.arange(len(pairs)), worst_template]
        possible = np.flatnonzero((worst.min(axis=1) <= 0)).tolist()
        live_possible = sorted(set(live) & set(possible))

        def active(gap, candidates):
            forms = (-gap).tolist()
            regions = {}
            for p in candidates:
                if gap[p].min() > 0:
                    continue
                region = clip(first[p], forms[p], 1 << (g + 1))
                if region:
                    regions[p] = region
            return forms, regions

        def add_edges(found, forms, regions, templates, allowed=None):
            for p, q in combinations(regions, 2):
                edge = (p, q)
                if edge in found or (allowed is not None and edge not in allowed):
                    continue
                stats["joint_checks"] += 1
                region = clip(regions[p], qualified[q], 1 << (g + 2))
                if not region:
                    continue
                region = clip(region, forms[q], 1 << (g + 3))
                if not region:
                    continue
                point = region[0][0]
                if any(
                    sum(x * y for x, y in zip(point, row)) < 0
                    for row in (qualified[p], qualified[q], forms[p], forms[q])
                ):
                    raise RuntimeError("Generated edge witness violates a halfspace")
                found[edge] = [drop, int(templates[p]), int(templates[q]), criterion_weight(point, W)]

        separate_forms, separate = active(worst, live_possible)
        zero[policy].update(separate)
        add_edges(targets["separate"], separate_forms, separate, worst_template)
        for template in range(-1, m):
            if template == drop and drop != -1:
                continue
            new_gap = survivor if template == -1 else survivor + contribution[:, template]
            forms, template_risks = active(new_gap, separate)
            shared_template.fill(template)
            add_edges(targets["shared"], forms, template_risks, shared_template, targets["separate"])
        if drop == -1:
            for mode in MODES:
                both[mode].update(addition[mode])
            zero["both"].update(zero["addition"])

    fields = {"addition": addition, "both": both}
    print(tag, space, "joint weight checks", stats["joint_checks"], flush=True)
    return pairs.tolist(), fields, zero


def audit(n, counts, pairs, space, policy, mode, witnesses):
    """Recompute each saved witness's qualification, survival and two losses."""
    g, m, _ = counts.shape
    original = counts.sum(axis=2)
    for (p, q), (drop, t1, t2, weight) in witnesses.items():
        if not -1 <= drop < m or (policy == "addition" and drop != -1):
            raise ValueError("Inadmissible withdrawal index")
        if mode == "shared" and t1 != t2:
            raise ValueError("The shared entrant must have one template")
        if len(weight) != g or min(weight) < 0 or sum(weight) <= 0:
            raise ValueError("Invalid criterion weights")
        if space == "near" and 4 * g * min(weight) < 3 * sum(weight):
            raise ValueError("Weight vector is outside the near-equal simplex")
        for direction, t in ((p, t1), (q, t2)):
            a, b = pairs[direction]
            if drop in (a, b) or not -1 <= t < m or (t == drop and drop >= 0):
                raise ValueError("A claimed endpoint or template departed")
            old = [int(original[k, b] - original[k, a]) for k in range(g)]
            new = [
                old[k]
                - (int(counts[k, b, drop] - counts[k, a, drop]) if drop >= 0 else 0)
                + (int(counts[k, b, t] - counts[k, a, t]) if t >= 0 else 0)
                for k in range(g)
            ]
            if 4 * sum(w * x for w, x in zip(weight, old)) < n * sum(weight):
                raise ValueError("A saved edge lacks its original lead")
            if sum(w * x for w, x in zip(weight, new)) > 0:
                raise ValueError("A saved edge lacks a post-release loss")


def solve_graph(solver, vertices, graph, max_nodes):
    lines = [f"{vertices} {len(graph)} {max_nodes}"]
    lines.extend(f"{p} {q}" for p, q in sorted(graph))
    result = run([str(solver)], input="\n".join(lines), check=True, capture_output=True, text=True)
    stats, members = result.stdout.splitlines()
    size, upper, greedy, nodes = map(int, stats.split())
    chosen = list(map(int, members.split()))
    chosen_set = set(chosen)
    if not 0 <= greedy <= size <= upper <= vertices or len(chosen_set) != size:
        raise ValueError("Inconsistent independent-set bounds")
    if any(not 0 <= v < vertices for v in chosen):
        raise ValueError("Unknown vertex in independent set")
    if any(p in chosen_set and q in chosen_set for p, q in graph):
        raise ValueError("An edge occurs inside a selected list")
    return chosen, upper, greedy, nodes


def solve(tag, space, pairs, edges, risks, n, counts, solver, max_nodes):
    views = []
    graphs = {}
    for policy in POLICIES:
        graphs[policy] = {}
        if not edges[policy]["shared"].keys() <= edges[policy]["separate"].keys():
            raise RuntimeError("Shared graph must be contained in the separate graph")
        for mode in MODES:
            started = monotonic()
            graph = edges[policy][mode]
            audit(n, counts, pairs, space, policy, mode, graph)
            chosen, upper, greedy, nodes = solve_graph(solver, len(pairs), graph, max_nodes)
            row = dict(
                tag=tag, space=space, policy=policy, mode=mode, eligible=len(pairs),
                zero=len(pairs) - len(risks[policy]), one=len(chosen), upper=upper,
                edges=len(graph), greedy=greedy, search_nodes=nodes,
            )
            views.append(row)
            graphs[policy][mode] = {
                "chosen": chosen,
                "upper": upper,
                "witnesses": [[*pair, *data] for pair, data in sorted(graph.items())],
            }
            print(row, f"{monotonic() - started:.2f} s", flush=True)
    return views, graphs


def check_unrestricted(bundle, tag, space, names, pairs, edges, extra):
    file = bundle / "entrant" / f"{tag}.{space}.json.gz"
    with gzip_open(file, "rt", encoding="utf-8") as source:
        saved = load(source)
    if saved["names"] != names or saved["pairs"] != pairs:
        raise ValueError(f"{tag} {space}: incompatible comparison identifiers")
    for policy in POLICIES:
        unrestricted = {tuple(row[:2]) for row in saved["results"][policy]["witnesses"]}
        separate = unrestricted | {tuple(row[:2]) for row in extra[f"{tag}.{space}"][policy]}
        if not edges[policy]["shared"].keys() <= unrestricted:
            raise ValueError(f"{tag} {space} {policy}: shared template added a new edge")
        if edges[policy]["separate"].keys() != separate:
            raise ValueError(f"{tag} {space} {policy}: separate comparator edge sets disagree")


def write_csv(file, fields, rows):
    with file.open("w", newline="", encoding="utf-8") as stream:
        writer = DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tags", nargs="+", choices=TAGS, default=TAGS)
    parser.add_argument("--spaces", nargs="+", choices=SPACES, default=SPACES)
    parser.add_argument("--check-unrestricted", action="store_true")
    parser.add_argument("--solver", type=Path, required=True, help="Compiled independent.cpp")
    parser.add_argument("--max-nodes", type=int, default=1000000)
    args = parser.parse_args()
    if len(set(args.tags)) != len(args.tags) or len(set(args.spaces)) != len(args.spaces):
        parser.error("Each requested view and weight domain must appear once")

    if args.max_nodes < 0:
        parser.error("--max-nodes must be nonnegative")
    solver = args.solver.resolve(strict=True)

    # Reuse the bundle's exact polytope and graph optimization implementations.
    sys.path.insert(0, str(args.bundle / "src"))
    from core import domain
    from joint import clip

    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    totals = {(space, policy, mode): Counter() for space in args.spaces for policy in POLICIES for mode in MODES}
    if args.check_unrestricted:
        with gzip_open(args.bundle / "entrant" / "relaxed_only_edges.json.gz", "rt", encoding="utf-8") as source:
            extra = load(source)
        with (args.bundle / "entrant" / "relaxed_views.csv").open(encoding="utf-8") as source:
            baseline = {(row["tag"], row["space"], row["policy"]): row for row in DictReader(source)}
    for tag in args.tags:
        n, names, counts = read_view(args.bundle, tag)
        for space in args.spaces:
            t0 = monotonic()
            pairs, edges, risks = graphs(tag, space, n, names, counts, clip, domain)
            if args.check_unrestricted:
                check_unrestricted(args.bundle, tag, space, names, pairs, edges, extra)
            table, result = solve(tag, space, pairs, edges, risks, n, counts, solver, args.max_nodes)
            if args.check_unrestricted:
                for row in table:
                    if row["mode"] != "separate":
                        continue
                    previous = baseline[tag, space, row["policy"]]
                    optimum = int(previous["relaxed_one"])
                    if not row["one"] <= optimum <= row["upper"] or row["zero"] != int(previous["zero"]):
                        raise ValueError(f"{tag}, {space}, {row['policy']}: separate list counts disagree")
            rows.extend(table)
            for row in table:
                totals[space, row["policy"], row["mode"]].update({key: row[key] for key in FIELDS[4:]})
            record = dict(tag=tag, space=space, names=names, pairs=pairs, results=result)
            with (args.output / f"{tag}.{space}.json.gz").open("wb") as raw:
                with GzipFile(fileobj=raw, filename="", mtime=0, mode="wb") as archive:
                    archive.write(dumps(record, separators=(",", ":")).encode("utf-8"))
            print(tag, space, f"total {monotonic() - t0:.2f} s", flush=True)
    write_csv(args.output / "views.csv", FIELDS, rows)
    write_csv(args.output / "totals.csv", FIELDS[1:], (
        dict(space=space, policy=policy, mode=mode, **stats)
        for (space, policy, mode), stats in totals.items()
    ))


if __name__ == "__main__":
    main()
