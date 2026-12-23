"""Independent exact checks of the free-cut qualification and strict-loss sensitivity."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from pathlib import Path
import sys

import numpy as np

MARGINS = tuple(map(Fraction, ("1/10", "1/5", "1/4", "13/50", "3/10", "1/2", "1/4")))
QUARTER = 2
STRICT = 6


def checked_level(value):
    if type(value) is not int or not 0 <= value < STRICT:
        raise ValueError("Invalid weak-threshold index")
    return value


def initialize(bundle):
    global B, reader, IntegerProof, minimal_masks, clip
    B = bundle
    sys.path[:0] = [str(B), str(B / "src")]
    from readers import verify as reader
    from live.verify import IntegerProof
    from reader_coverage.solve import minimal_masks
    from joint import clip


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def forms_region(poly, forms, g, strict):
    for i, form in enumerate(forms):
        poly = clip(poly, form, 1 << (g + 2 + i))
        if not poly:
            return ()
    if strict and any(not any(dot(w, form) > 0 for w, _ in poly) for form in forms):
        return ()
    return poly


def entirely_excluded(poly, x, y, capacity, strict):
    """Exact integer split independent of the producing solver's entrant packing."""
    g = len(capacity)

    def search(lo, hi):
        first, last = add(x, lo), add(y, tuple(c - h for c, h in zip(capacity, hi)))
        combined = add(add(x, y), capacity)
        forms = tuple(tuple(-v for v in row) for row in (first, last, combined))
        region = forms_region(poly, forms, g, strict)
        if not region:
            return True
        if lo == hi:
            return False
        # Any corner may immediately furnish a witness through integer packing.
        w = region[0][0]
        widths = tuple(b - a for a, b in zip(lo, hi))
        if not reader.exclude(w, w, widths, -dot(w, first) - strict,
                              dot(w, last) + dot(w, widths) + strict):
            return False
        coordinate = max(range(g), key=lambda i: widths[i])
        mid = (lo[coordinate] + hi[coordinate]) // 2
        return search(lo, hi[:coordinate] + (mid,) + hi[coordinate + 1:]) and search(
            lo[:coordinate] + (mid + 1,) + lo[coordinate + 1:], hi
        )

    return search((0,) * g, capacity)


def csv_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        table = {}
        for row in csv.DictReader(stream):
            view = row.pop("view", "")
            key = view, row.pop("margin"), int(row.pop("strict"))
            assert key not in table
            table[key] = {k: int(v) for k, v in row.items()}
        return table


@dataclass
class Layer:
    pairs: list
    active: np.ndarray
    forms: dict
    regions: dict
    risk: dict
    drop_masks: dict
    common: dict
    across: dict
    lists: dict


def weight(values, form, label):
    w = tuple(reader.integers(values, len(form), 0, reader.MAX_JSON_INT, label))
    assert sum(w) > 0 and dot(w, form) >= 0, label
    return w


def prepare(raw, metadata):
    n, g, m = raw.shape
    all_pairs = list(permutations(range(m), 2))
    identity = {p: i for i, p in enumerate(all_pairs)}
    preceding = np.stack([(raw > raw[:, :, [method]]).sum(axis=0) for method in range(m)])
    before = preceding.sum(axis=0)
    a, b = np.asarray(all_pairs).T
    old = (before[:, b] - before[:, a]).T
    prec = np.concatenate((np.zeros((1, g, m), dtype=np.int64), preceding))
    adjusted = before[None] - prec
    survivor = (adjusted[:, :, b] - adjusted[:, :, a]).transpose(0, 2, 1)
    adverse = preceding[b, :, a]
    floors = survivor - adverse[None]
    assert metadata["cases"] == n and len(metadata["criteria"]) == g
    return all_pairs, identity, old, survivor, floors


def read_layers(raw, data, strict_data, targets, names, prep):
    n, g, m = raw.shape
    all_pairs, identity, old, survivor, floors = prep
    assert data["names"] == strict_data["names"] == names
    assert set(targets) == set(map(str, range(len(MARGINS))))
    archived_pairs = [identity[tuple(p)] for p in data["pairs"]]
    strict_pairs = [identity[tuple(p)] for p in strict_data["pairs"]]
    basis = [(tuple(int(i == j) for j in range(g)), ((1 << g) - 1) ^ (1 << i)) for i in range(g)]
    layers = []
    for ix, margin in enumerate(MARGINS):
        strict = int(ix == STRICT)
        result = targets[str(ix)]
        assert set(result) == {"pairs", "across", "per_lists", "union_lists"}
        forms0 = margin.denominator * old - margin.numerator * n
        selected = np.flatnonzero(forms0.max(axis=1) >= 0).tolist()
        assert [list(all_pairs[i]) for i in selected] == result["pairs"]
        if strict:
            assert selected == strict_pairs
        else:
            entry = data["layers"][ix]
            assert Fraction(entry["margin"]) == margin and selected == [archived_pairs[i] for i in entry["eligible"]]
        forms = {i: tuple(map(int, forms0[i])) for i in selected}
        regions = {i: clip(basis, q, 1 << g) for i, q in forms.items()}
        assert all(regions.values())
        risk, drop_masks = {}, {}
        for i, q in forms.items():
            local = {}
            for d in range(-1, m):
                if d in all_pairs[i]:
                    continue
                floor = floors[d + 1, i].tolist()
                corners = tuple(w for w, _ in regions[i] if dot(w, floor) <= -strict)
                if corners:
                    local[d] = corners
            risk[i] = local
            drop_masks[i] = sum(1 << (d + 1) for d in local)
        common, across = {}, {}
        common_rows = strict_data["results"]["both"]["witnesses"] if strict else data["witnesses"]["integer"]
        for witness in common_rows:
            if strict:
                u, v, d, w, effects = witness
                reader.integer(u,0,len(strict_pairs)-1,"first index")
                reader.integer(v,0,len(strict_pairs)-1,"second index")
                edge = strict_pairs[u], strict_pairs[v]
                top = STRICT
            else:
                u, v, top, d, w, effects = witness
                checked_level(top)
                reader.integer(u,0,len(archived_pairs)-1,"first index")
                reader.integer(v,0,len(archived_pairs)-1,"second index")
                if top < ix:
                    continue
                edge = archived_pairs[u], archived_pairs[v]
            assert edge[0] < edge[1] and edge not in common
            assert type(d) is int and d in risk[edge[0]] and d in risk[edge[1]]
            common[edge] = (d, w, effects) if top == ix else None
        for row in result["across"]:
            u, v, d, x, y, k = reader.array(row, 6, "across witness")
            edge = selected[reader.integer(u, 0, len(selected) - 1, "vertex")], selected[
                reader.integer(v, 0, len(selected) - 1, "vertex")
            ]
            assert edge[0] < edge[1] and edge not in across
            assert type(d) is int and d in risk[edge[0]] and d in risk[edge[1]]
            across[edge] = d, x, y, k
        assert common.keys() <= across.keys()
        assert len(common) == (strict_data["results"]["both"]["edges"] if strict else entry["integer"]["edges"])
        layers.append(Layer(selected, forms0.sum(axis=1) >= 0, forms, regions, risk, drop_masks,
                            common, across, {k: result[k + "_lists"] for k in ("per", "union")}))
    for earlier, later in zip(layers[:5], layers[1:6]):
        assert set(later.pairs) <= set(earlier.pairs)
        assert later.common.keys() <= earlier.common.keys() and later.across.keys() <= earlier.across.keys()
    assert layers[STRICT].common.keys() == layers[QUARTER].common.keys()
    assert layers[STRICT].across.keys() == layers[QUARTER].across.keys()
    return layers


def validate_all(raw, layers, prep):
    _, g, m = raw.shape
    pairs, _, _, survivor, floors = prep
    lookup = reader.cut_tables(int(raw.max()))
    totals = Counter()
    for i, j in combinations(layers[0].pairs, 2):
        edge = i, j
        if not layers[0].drop_masks[i] & layers[0].drop_masks[j]:
            continue
        profile = reader.CutProfile(raw, pairs[i] + pairs[j], lookup)
        cap = tuple(profile.cap)
        across_absence, common_absence = False, False
        for ix, layer in enumerate(layers):
            strict = int(ix == STRICT)
            if i not in layer.forms or j not in layer.forms:
                continue
            witnesses = layer.across.get(edge)
            if witnesses is not None:
                d, a, b, k = witnesses
                x = weight(a, layer.forms[i], "first across weight")
                y = weight(b, layer.forms[j], "second across weight")
                k = tuple(reader.integers(k, g, 0, len(raw), "across steps"))
                assert all(v <= c for v, c in zip(k, cap)), (edge, ix, "steps")
                dx, dy = profile.replay(k)
                p, q = survivor[d + 1, i].tolist(), survivor[d + 1, j].tolist()
                assert add(p, dx) == add(floors[d + 1, i].tolist(), k)
                assert add(q, dy) == add(floors[d + 1, j].tolist(), tuple(c - v for c, v in zip(cap, k)))
                assert dot(x, add(p, dx)) <= -strict and dot(y, add(q, dy)) <= -strict, (edge, ix, "across loss")
                totals["across_witnesses"] += 1
            # The strict quarter edge set equals the checked weak quarter
            # edge set; strict negatives follow from weak negatives there.
            if strict:
                continue
            if witnesses is None and not across_absence:
                across_absence = True
                if not common_absence:
                    common_absence = True
                for d, options in layer.risk[i].items():
                    others = layer.risk[j].get(d, ())
                    if not others:
                        continue
                    p, q = floors[d + 1, i].tolist(), floors[d + 1, j].tolist()
                    for w, z in product(options, others):
                        assert reader.exclude(w, z, cap, -dot(w, p), dot(z, add(q, cap))), (
                            ix, edge, d, "missing across edge"
                        )
                    totals["across_excluded_contexts"] += 1
            if edge in layer.common:
                continue
            if not common_absence:
                common_absence = True
                poly = clip(layer.regions[i], layer.forms[j], 2 << g)
                if not poly:
                    totals["common_joint_qualification_exclusions"] += 1
                    continue
                for d in layer.risk[i].keys() & layer.risk[j].keys():
                    p, q = floors[d + 1, i].tolist(), floors[d + 1, j].tolist()
                    assert entirely_excluded(poly, p, q, cap, 0), (ix, edge, d, "missing common edge")
                    totals["common_excluded_contexts"] += 1
        for ix, layer in enumerate(layers):
            stored = layer.common.get(edge)
            if stored is None:
                continue
            d, saved_weight, effects = stored
            w = weight(saved_weight, layer.forms[i], "common first qualification")
            assert dot(w, layer.forms[j]) >= 0
            strict = int(ix == STRICT)
            if effects is None:
                assert d >= 0 and max(dot(w, survivor[d + 1, k].tolist()) for k in edge) <= -strict
                totals["common_witnesses"] += 1
                totals["deletion_only_common_witnesses"] += 1
                continue
            entries = [reader.integers(row, 2, -len(raw), len(raw), "common effects")
                       for row in reader.array(effects, g, "common effects")]
            dx, dy = zip(*entries)
            base_floor = floors[d + 1, i].tolist()
            base_gap = survivor[d + 1, i].tolist()
            k = tuple(x - y + z for x, y, z in zip(dx, base_floor, base_gap))
            assert all(0 <= v <= c for v, c in zip(k, cap))
            assert tuple(map(tuple, profile.replay(k))) == (dx, dy), (ix, edge, "common rank cuts")
            assert dot(w, add(base_gap, dx)) <= -strict
            assert dot(w, add(survivor[d + 1, j].tolist(), dy)) <= -strict
            totals["common_witnesses"] += 1
    loaded_across = sum(len(layer.across) for layer in layers)
    loaded_common = sum(sum(w is not None for w in layer.common.values()) for layer in layers)
    assert totals["across_witnesses"] == loaded_across and totals["common_witnesses"] == loaded_common
    return totals


def check_policies(layer, row, ix, raw, prep):
    _, _, m = raw.shape
    pairs, _, _, survivor, floors = prep
    selected, active = layer.pairs, layer.active[layer.pairs]
    assert row["eligible"] == len(selected) and row["equal"] == int(active.sum())
    local = {p: i for i, p in enumerate(selected)}
    strict = int(ix == STRICT)
    preceding = np.stack([(raw > raw[:, :, [method]]).sum(axis=0) for method in range(m)])
    a, b = np.asarray([pairs[i] for i in selected]).T
    quota, actual = [], set()
    for d in range(-1, m):
        live = active & (a != d) & (b != d)
        mask = sum(1 << int(i) for i in np.flatnonzero(live))
        risks = np.flatnonzero(live & (floors[d + 1, selected].sum(axis=1) <= -strict))
        quota.extend([mask ^ (1 << int(i)) for i in risks] or [mask])
        for template in [-1] + [i for i in range(m) if i != d]:
            gaps = survivor[d + 1, selected].sum(axis=1)
            if template >= 0:
                gaps = gaps + (preceding[template][:, b] - preceding[template][:, a]).sum(axis=0)
            actual.add(sum(1 << int(i) for i in np.flatnonzero(live & (gaps > -strict))))
    quota = minimal_masks(quota)
    n = len(selected)
    for mode, source in (("per", layer.common), ("union", layer.across)):
        edges = {(local[a], local[b]) for a, b in source}
        assert len(edges) == row[mode + "_edges"]
        proof = IntegerProof(n, edges)
        length = row[mode + "_length"]
        lists = reader.array(layer.lists[mode], 3, "policy lists")
        proof.rule_out([(proof.universe, length + 1)])
        for label, subset in zip(("length", "coverage", "longest"), lists):
            chosen = reader.selection(subset, n, edges, label)
            if label != "coverage":
                assert len(chosen) == length
            if label == "length":
                continue
            if label == "coverage":
                assert all(active[i] for i in chosen)
            bits = sum(1 << i for i in chosen)
            score = row[mode + "_" + label]
            assert min((bits & m).bit_count() for m in actual) == score
            assert min((bits & m).bit_count() for m in quota) == score
            req = [(m, score + 1) for m in quota]
            if label == "longest":
                req.append((proof.universe, length))
            proof.rule_out(req)
        proof.partition.cache_clear()


def verify_view(args):
    inputs, certs, tag, views = args
    stem, top = tag.rsplit("_", 1)
    name = f"{stem}_performance_top{top}.csv"
    manifest = json.loads((B / "reader_coverage/sources.json").read_text(encoding="utf-8"))
    assert sha256((inputs / name).read_bytes()).hexdigest() == manifest["inputs/" + name]["sha256"]
    raw, names = reader.read_ranks(inputs, tag)
    with (inputs / name).open(encoding="utf-8", newline="") as stream:
        criteria = [field for field in next(csv.reader(stream)) if field.startswith("Rank_")]
    data = reader.load(B / "entrant_margin/results" / f"{tag}.json.gz")
    strict = reader.load(B / "entrant_strict/results" / f"{tag}.simplex.json.gz")
    assert data["criteria"] == criteria
    targets = reader.load(certs / f"{tag}.json.gz")
    prep = prepare(raw, data)
    layers = read_layers(raw, data, strict, targets, names, prep)
    reference = reader.load(B / "reader_coverage/reader-graphs" / f"{tag}.simplex.both.json.gz")
    fixed = layers[QUARTER]
    assert reference["pairs"] == [list(prep[0][i]) for i in fixed.pairs]
    assert {(fixed.pairs[a], fixed.pairs[b]) for a, b, *_ in reference["union"]} == fixed.across.keys()
    audited = validate_all(raw, layers, prep)
    for ix, layer in enumerate(layers):
        check_policies(layer, views[tag, str(MARGINS[ix]), int(ix == STRICT)], ix, raw, prep)
    print(tag, dict(audited), "14 policies verified", flush=True)
    return audited


def main():
    parser = ArgumentParser(description=__doc__)
    for opt in ("bundle", "inputs", "certificates"):
        parser.add_argument("--" + opt, type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--tags", nargs="+")
    args = parser.parse_args()
    if not __debug__ or args.workers < 1:
        parser.error("Enable Python assertions and use at least one worker")
    initialize(args.bundle)
    tables = csv_table(args.certificates / "views.csv")
    reported = csv_table(args.certificates / "totals.csv")
    tags = args.tags or reader.VIEWS
    settings = [(str(m), int(i == STRICT)) for i, m in enumerate(MARGINS)]
    assert set(tables) == {(tag, *setting) for tag in reader.VIEWS for setting in settings}
    assert set(reported) == {("", *setting) for setting in settings}
    for setting in settings:
        first = tables[(reader.VIEWS[0], *setting)]
        expected = {k: sum(tables[(tag, *setting)][k] for tag in reader.VIEWS) for k in first}
        assert reported[("", *setting)] == expected
    jobs = [(args.inputs, args.certificates, tag, tables) for tag in tags]
    if args.workers == 1:
        audits = list(map(verify_view, jobs))
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            audits = list(pool.map(verify_view, jobs))
    total = Counter()
    for stats in audits:
        total.update(stats)
    print(f"Verified {len(tags)} views, {7 * len(tags)} sensitivity layers, "
          f"{14 * len(tags)} policies and aggregate tables.", dict(total), flush=True)


if __name__ == "__main__":
    main()

