"""Verify graph witnesses and selected lists from the pinned ranking files."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictReader, DictWriter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import monotonic

import numpy as np

from nonedges import raw_ranks, rerank, separation, singleton_possible
from sweep import MARGINS, MODES, qualifications, read_json, write_json
from projected import decide
from verify import span_vertices, verify_optimum


def dot(weight, row):
    return sum(w * int(c) for w, c in zip(weight, row, strict=True))


def cut_forms(ranks, first, second):
    # Independently evaluate each distinct endpoint threshold directly.
    ends = ranks[:, :, [*first, *second]]
    precedes = ends[..., None] < ends[:, :, None, :]
    x = precedes[..., 1].astype(np.int8) - precedes[..., 0]
    y = precedes[..., 3].astype(np.int8) - precedes[..., 2]
    left_x = x.min(axis=-1)
    min_y = y.min(axis=-1)
    left_y = np.where(x == left_x[..., None], y, 2).min(axis=-1)
    step = left_y > min_y
    assert np.array_equal(left_y - min_y, step)
    return x, y, left_x, left_y, min_y, step


def reconstruct_changes(cuts, saved):
    x, y, left_x, left_y, _, step = cuts
    selected = np.asarray(saved, dtype=np.int64)
    required = selected[:, 0] - left_x.sum(axis=0)
    assert np.all((required >= 0) & (required <= step.sum(axis=0)))
    switch = step & (step.cumsum(axis=0) <= required[None, :])
    permitted = (x == (left_x + switch)[..., None]) & (y == (left_y - switch)[..., None])
    assert permitted.any(axis=-1).all()
    # Select an actual cut and recompute both effects.
    chosen = permitted.argmax(axis=-1)[..., None]
    actual = np.stack([
        np.take_along_axis(v, chosen, axis=-1)[:, :, 0].sum(axis=0) for v in (x, y)
    ], axis=1)
    assert np.array_equal(actual, selected)
    return actual.T


def validate_control(data, graphs, bundle, delta):
    tag, names, pairs = (data[k] for k in ("tag", "names", "pairs"))
    archived = read_json(bundle / "entrant" / f"{tag}.simplex.json.gz")
    assert names == archived["names"], tag
    layer = data["layers"][MARGINS.index(Fraction(1, 4))]
    indices = {tuple(pair): k for k, pair in enumerate(pairs)}
    moved = [indices[tuple(pair)] for pair in archived["pairs"]]
    assert layer["eligible"] == moved, (tag, "frozen eligible identities")
    previous = archived["results"]["both"]
    assert {p for p, *_ in layer["risky"]} == {
        moved[p] for p, *_ in previous["risky"]
    }, (tag, "frozen individual vulnerability identities")
    exact = {(moved[p], moved[q]) for p, q, *_ in previous["witnesses"]}
    extra = {(moved[p], moved[q]) for p, q, *_ in delta[f"{tag}.simplex"]["both"]}
    assert graphs["integer"] == graphs["fractional"] == exact, (tag, "frozen shared edge identities")
    assert graphs["independent"] == exact | extra, (tag, "frozen independent edge identities")
    assert len(layer["integer"]["chosen"]) == previous["one"], (tag, "frozen shared optimum")
    with (bundle / "entrant" / "relaxed_views.csv").open(newline="") as stream:
        row, = [row for row in DictReader(stream)
                if (row["tag"], row["space"], row["policy"]) == (tag, "simplex", "both")]
    assert len(layer["independent"]["chosen"]) == int(row["relaxed_one"]), (tag, "frozen independent optimum")


def excluded(forms):
    if separation(forms):
        return "integer_separation"
    # The solver only proposes a separation certificate. If it cannot, use
    # an independent exact rational active-boundary feasibility test.
    g = forms.shape[1]
    boundaries = forms.tolist() + np.eye(g, dtype=np.int64).tolist()
    if span_vertices(boundaries, g) is None:
        return "rational_boundaries"
    return None


def verify_view(data, ranks, names, bundle, delta):
    started = monotonic()
    tag, pairs = data["tag"], data["pairs"]
    assert names == data["names"]
    n, g, m = ranks.shape
    assert n == data["cases"] and g == len(data["criteria"])
    a, b = np.asarray(pairs).T
    totals = rerank(ranks)
    gaps = (totals[:, :, b] - totals[:, :, a]).transpose(0, 2, 1)
    # Reconstruct the adverse entrant explicitly for each candidate.
    thresholds = np.where(ranks[:, :, b] < ranks[:, :, a], ranks[:, :, b], ranks.max(axis=2)[..., None])
    adverse = ((thresholds < ranks[:, :, b]).sum(axis=0) - (thresholds < ranks[:, :, a]).sum(axis=0)).T
    loss = -gaps - adverse[None]
    forms = [qualifications(gaps[0], margin, n) for margin in MARGINS]
    assert 2 * max(int(np.abs(loss).max()), *(int(np.abs(f).max()) for f in forms)) ** 2 <= np.iinfo(np.int64).max
    single = [singleton_possible(f, loss, names, pairs) for f in forms]

    witness_by_pair = {}
    for mode, edges in data["witnesses"].items():
        for p, q, level, drop, weight, value in edges:
            assert 0 <= p < q < len(pairs)
            witness_by_pair.setdefault((p, q), {})
            assert mode not in witness_by_pair[p, q]
            witness_by_pair[p, q][mode] = (level, drop, weight, value)
    witness_counts = Counter()
    for (p, q), edge in witness_by_pair.items():
        cut = cut_forms(ranks, pairs[p], pairs[q]) if "fractional" in edge else None
        for mode, (level, drop, weight, value) in edge.items():
            assert 0 <= level < len(MARGINS) and -1 <= drop < m and drop not in pairs[p] + pairs[q]
            assert len(weight) == g and min(weight) >= 0 and sum(weight) > 0
            assert all(type(w) is int for w in weight)
            assert min(dot(weight, row) for row in forms[level][[p, q]]) >= 0
            if mode == "integer":
                effects = reconstruct_changes(cut, value)
                new = gaps[drop + 1, [p, q]] + effects
                assert max(dot(weight, row) for row in new) <= 0
            else:
                assert value is None
                assert min(dot(weight, row) for row in loss[drop + 1, [p, q]]) >= 0
                if mode == "fractional":
                    summed = -(gaps[drop + 1, p] + gaps[drop + 1, q]) - (cut[2] + cut[3]).sum(axis=0)
                    assert dot(weight, summed) >= 0
            witness_counts[mode] += 1

    previous_vertices, previous_graphs = None, None
    layer_checks = []
    for level, layer in enumerate(data["layers"]):
        margin = MARGINS[level]
        assert str(margin) == layer["margin"]
        vertices = layer["eligible"]
        assert vertices == np.flatnonzero(forms[level].max(axis=-1) >= 0).tolist()
        assert {p for p, *_ in layer["risky"]} == set(np.flatnonzero(single[level].any(axis=0)))
        for p, drop, weight in layer["risky"]:
            assert -1 <= drop < m and len(weight) == g and min(weight) >= 0 and sum(weight) > 0
            assert drop not in pairs[p]
            assert dot(weight, forms[level][p]) >= 0 and dot(weight, loss[drop + 1, p]) >= 0
        graphs = {
            mode: {pq for pq, witness in witness_by_pair.items() if mode in witness and witness[mode][0] >= level}
            for mode in MODES
        }
        # Use names as graph identities so a changing eligible index cannot
        # masquerade as a change (or lack of change) in the graph.
        labels = [tuple(names[k] for k in pair) for pair in pairs]
        named_vertices = {labels[k] for k in vertices}
        named_graphs = {mode: {(labels[p], labels[q]) for p, q in edges} for mode, edges in graphs.items()}
        if previous_vertices is not None:
            assert named_vertices <= previous_vertices
            assert all(named_graphs[mode] <= previous_graphs[mode] for mode in MODES)
        previous_vertices, previous_graphs = named_vertices, named_graphs
        assert graphs["integer"] <= graphs["fractional"] <= graphs["independent"]
        if margin == Fraction(1, 4):
            validate_control(data, graphs, bundle, delta)

        checks = {}
        local = {p: i for i, p in enumerate(vertices)}
        for mode in MODES:
            chosen = layer[mode]["chosen"]
            assert len(set(chosen)) == len(chosen) and set(chosen) <= set(vertices)
            assert len(graphs[mode]) == layer[mode]["edges"] and all(
                (p, q) not in graphs[mode] for p, q in combinations(chosen, 2)
            )
            if mode == "fractional" and graphs[mode] == graphs["integer"] and chosen == layer["integer"]["chosen"]:
                checks[mode] = checks["integer"].copy()
                continue
            upper_nodes = verify_optimum(
                len(vertices), {(local[p], local[q]) for p, q in graphs[mode]}, [local[p] for p in chosen]
            )
            assert upper_nodes == layer[mode]["upper_nodes"], (tag, margin, mode, "upper-bound replay")
            counters = Counter(upper_nodes=upper_nodes)
            for p, q in combinations(chosen, 2):
                counters["pairs"] += 1
                cuts = None
                for drop in range(-1, m):
                    if drop in pairs[p] + pairs[q]:
                        continue
                    counters["contexts"] += 1
                    row = drop + 1
                    if not (single[level][row, p] and single[level][row, q]):
                        counters["individual_exclusions"] += 1
                        continue
                    signed = [forms[level][p], forms[level][q], loss[row, p], loss[row, q]]
                    if mode != "independent":
                        if cuts is None:
                            cuts = cut_forms(ranks, pairs[p], pairs[q])
                        first, second = cuts[2].sum(axis=0), cuts[3].sum(axis=0)
                        signed.append(-gaps[row, p] - gaps[row, q] - first - second)
                    reason = excluded(np.asarray(signed))
                    if reason is not None:
                        counters[reason] += 1
                        continue
                    assert mode == "integer", (tag, margin, mode, p, q, drop, "missed conflict")
                    cap = cuts[5].sum(axis=0)
                    assert decide(
                        forms[level][p].tolist(), forms[level][q].tolist(),
                        (gaps[row, p] + first).tolist(), (gaps[row, q] + second).tolist(),
                        cap.tolist(), [1] * g, 1,
                    ) is None, (tag, margin, mode, p, q, drop, "missed integral conflict")
                    counters["integer_search_exclusions"] += 1
            assert counters["pairs"] == len(chosen) * (len(chosen) - 1) // 2
            assert counters["contexts"] == sum(v for k, v in counters.items() if k not in ("pairs", "contexts", "upper_nodes"))
            checks[mode] = dict(counters)
        layer_checks.append(dict(margin=str(margin), **checks))
        print(tag, margin, "verified witnesses, selected lists, same-label nesting and graph inclusions", flush=True)
    print(tag, dict(witness_counts), f"verification {monotonic() - started:.1f}s", flush=True)
    return dict(tag=tag, witnesses=dict(witness_counts), checks=layer_checks)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--bundle", required=True, type=Path)
    cli.add_argument("--inputs", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--tags", nargs="+")
    args = cli.parse_args()
    paths = sorted(args.inputs.glob("*_performance_top*.csv"))
    assert len(paths) == 12
    source = json.loads((args.bundle / "sources.json").read_text())
    delta = read_json(args.bundle / "entrant" / "relaxed_only_edges.json.gz")
    for path in paths:
        tag = path.stem.replace("_performance_top", "_")
        if args.tags is not None and tag not in args.tags:
            continue
        digest = sha256(path.read_bytes()).hexdigest()
        assert digest == source[f"inputs/{path.name}"]["sha256"], (path.name, "pinned hash")
        ranks, names, incomplete = raw_ranks(path, tag)
        data = read_json(args.output / f"{tag}.json.gz")
        result = verify_view(data, ranks, names, args.bundle, delta)
        result.update(input=path.name, sha256=digest, incomplete_cases=incomplete)
        write_json(args.output / f"{tag}.verified.json.gz", result)


if __name__ == "__main__":
    main()

