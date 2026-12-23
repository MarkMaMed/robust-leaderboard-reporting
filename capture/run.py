"""Exact overlap of observed reentry events and incumbent-template stress families."""
import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, permutations
import json
from math import gcd
from pathlib import Path

import numpy as np

FAMILIES = ("cellular_iid", "cellular_ood", "chemical_combo", "chemical_single",
            "genetic_combo", "genetic_single")
DOMAINS = ("simplex", "near", "equal")
MODES = ("model_weights", "same_as_observed")
EXPECTED_EVENTS = (284, 9, 1)


def load_views(root):
    """Match the frozen common case panel before omitting CPA or the entrant."""
    for family in FAMILIES:
        for size in (100, 5000):
            path = root / f"{family}_performance_top{size}.csv"
            cases = defaultdict(dict)
            names = set()
            with path.open(encoding="utf-8-sig", newline="") as source:
                reader = csv.DictReader(source)
                criteria = [x for x in reader.fieldnames if x.startswith("Rank_")]
                for row in reader:
                    case = cases[row["DataSet"], row["op"]]
                    name = row["method"]
                    if name in case:
                        raise ValueError(f"Duplicate method in a case of {path}")
                    names.add(name)
                    case[name] = [int(row[x]) for x in criteria]
            included = sorted(names - ({"CPA"} if family.startswith("genetic") else set()))
            blocks = defaultdict(list)
            for (dataset, _), case in sorted(cases.items()):
                if case.keys() == names:
                    blocks[dataset].append([case[name] for name in included])
            ranks = {name: np.asarray(rows, dtype=np.int64).transpose(0, 2, 1)
                     for name, rows in sorted(blocks.items())}
            yield f"{family}_{size}", included, criteria, ranks


def ahead(raw):
    """Zero-based competition-rank contributions, [metric, better, worse]."""
    return (raw[:, :, :, None] < raw[:, :, None, :]).sum(axis=0, dtype=np.int64)


def rerank(raw):
    """Independent competition rerank by sorted positions, preserving ties."""
    order = np.argsort(raw, axis=2, kind="stable")
    values = np.take_along_axis(raw, order, axis=2)
    starts = np.concatenate((np.ones((*values.shape[:2], 1), dtype=bool),
                             values[:, :, 1:] != values[:, :, :-1]), axis=2)
    indices = np.maximum.accumulate(starts * np.arange(raw.shape[2]), axis=2)
    return np.take_along_axis(indices, np.argsort(order, axis=2), axis=2).sum(axis=0)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def primitive(point):
    factor = gcd(*point)
    return tuple(x // factor for x in point)


def det(rows):
    if not rows:
        return 1
    first, *rest = rows
    if not rest:
        return first[0]
    return sum((-1) ** j * x * det([r[:j] + r[j + 1:] for r in rest])
               for j, x in enumerate(first) if x)


def weight_vertices(rows):
    """Vertices of a simplex clipped by homogeneous integer inequalities."""
    if any(max(row) < 0 for row in rows):
        return ()
    g = len(rows[0])
    result = []
    for j in range(g):
        if min(row[j] for row in rows) >= 0:
            result.append(tuple(int(i == j) for i in range(g)))
    for size in range(2, min(g, len(rows) + 1) + 1):
        for support in combinations(range(g), size):
            short = [tuple(row[j] for j in support) for row in rows]
            crossing = [row for row in short if min(row) < 0 < max(row)]
            for active in combinations(crossing, size - 1):
                point = tuple((-1) ** i * det([r[:i] + r[i + 1:] for r in active])
                              for i in range(size))
                if max(point) < 0:
                    point = tuple(-x for x in point)
                if min(point) <= 0 or any(dot(row, point) < 0 for row in short):
                    continue
                full = [0] * g
                for index, val in zip(support, primitive(point)):
                    full[index] = val
                result.append(tuple(full))
    return tuple(dict.fromkeys(result))


def clip_independent(rows):
    """Independent exact vertex generation by clipping the edges of a simplex."""
    g = len(rows[0])
    poly = {tuple(int(i == j) for j in range(g)) for i in range(g)}
    active_rows = [tuple(int(i == j) for j in range(g)) for i in range(g)]
    for row in rows:
        vals = {point: dot(row, point) for point in poly}
        result = {point for point, val in vals.items() if val >= 0}
        bindings = {p: frozenset(i for i, r in enumerate(active_rows) if dot(r, p) == 0)
                    for p in poly}
        plus = [p for p in poly if vals[p] > 0]
        minus = [p for p in poly if vals[p] < 0]
        # An edge is a minimal face containing two different old vertices.
        for p in plus:
            for q in minus:
                shared = bindings[p] & bindings[q]
                if any(shared <= bindings[other] for other in poly if other not in (p, q)):
                    continue
                result.add(primitive(tuple(vals[p] * y - vals[q] * x for x, y in zip(p, q))))
        poly = result
        active_rows.append(row)
    return tuple(sorted(poly))


def feasible_signs(first, second):
    """Check the nonnegative quadrant of a convex hull, allowing a chord."""
    if max(first) < 0 or max(second) < 0:
        return None
    left, right = [], []
    for index, (a, b) in enumerate(zip(first, second)):
        if a >= 0 and b >= 0:
            return index, index, 1, 0
        if a > 0 > b:
            left.append((index, a, b))
        if b > 0 > a:
            right.append((index, a, b))
    for i, a, b in left:
        for j, c, d in right:
            if a * d >= b * c:
                return i, j, -c, a
    return None


def blend(poly, signs):
    i, j, a, b = signs
    return primitive(tuple(a * x + b * y for x, y in zip(poly[i], poly[j])))


def projected_pair(poly, rows):
    return tuple(tuple(dot(row, p) for p in poly) for row in rows)


def try_rows(poly, rows):
    signs = feasible_signs(*projected_pair(poly, rows))
    return blend(poly, signs) if signs else None


def transform(gap, domain):
    gap = tuple(map(int, gap))
    if domain == "equal":
        return (sum(gap),), len(gap)
    if domain == "near":
        return tuple(3 * sum(gap) + len(gap) * x for x in gap), 4 * len(gap)
    return gap, 1


def weights(point, domain, g):
    if domain == "equal":
        return (1,) * g
    return primitive(transform(point, domain)[0])


def direction_hash(directions, edges):
    payload = [sorted(directions), sorted(sorted(edge) for edge in edges)]
    return sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def old_and_observed(full, old, endpoints, n, domain, verify):
    qualifier, observed = {}, {}
    for a, b in permutations(endpoints, 2):
        converted, divisor = transform(old[:, b] - old[:, a], domain)
        row = tuple(4 * x - n * divisor for x in converted)
        if max(row) < 0:
            continue
        adverse, _ = transform(full[:, a] - full[:, b], domain)
        region = weight_vertices([row, adverse])
        if verify:
            assert set(region) == set(clip_independent([row, adverse]))
        if region:
            qualifier[a, b] = row
            observed[a, b] = adverse
    edges = {}
    for left, right in combinations(qualifier, 2):
        qualifications = [qualifier[left], qualifier[right]]
        actual = [observed[left], observed[right]]
        old_poly = weight_vertices(qualifications)
        if verify:
            assert set(old_poly) == set(clip_independent(qualifications))
        if not old_poly:
            continue
        actual_poly = weight_vertices(qualifications + actual)
        if verify:
            assert set(actual_poly) == set(clip_independent(qualifications + actual))
            assert bool(actual_poly) == bool(try_rows(old_poly, actual))
        if actual_poly:
            strict = all(any(dot(row, p) > 0 for p in actual_poly) for row in actual)
            edges[left, right] = (old_poly, actual_poly, actual, strict)
    return qualifier, edges


def sum_vectors(vectors):
    return tuple(map(sum, zip(*vectors)))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def subtract(a, b):
    return tuple(x - y for x, y in zip(a, b))


def project_templates(rows, poly):
    """Drop assignments dominated in both losses on every allowed weight vertex."""
    layers = []
    for alternatives in rows:
        unique = {}
        for name, changes in alternatives.items():
            value = tuple(x for row in projected_pair(poly, changes) for x in row)
            unique.setdefault(value, []).append(name)
        layers.append(tuple((value, tuple(names)) for value, names in unique.items()))
    return layers


def capped_profile(layers, old, poly, default, cap):
    """Branch over exceptions with exact componentwise bounds at old vertices."""
    size = len(poly)
    options, layers_sorted = [], []
    all_defaults = tuple(next(val for val, names in layer if default in names) for layer in layers)
    base = add(old, sum_vectors(all_defaults))
    for idx, (baseline, layer) in enumerate(zip(all_defaults, layers)):
        options_one = []
        for value, names in layer:
            if value == baseline:
                continue
            # Default cost is zero; any different choice costs one dataset.
            if any(all(x <= y for x, y in zip(value, rival)) and value != rival
                   for rival, _ in layer):
                continue
            options_one.append((names[0], subtract(value, baseline)))
        if options_one:
            options.append((idx, tuple(options_one)))
    options.sort(key=lambda item: -max(max(vec) for _, vec in item[1]))
    zero = (0,) * len(base)
    best_at = [tuple(max(0, *col) for col in zip(*(x for _, x in choices)))
               for _, choices in options]
    for start in range(len(options) + 1):
        future = best_at[start:]
        if not future:
            layers_sorted.append([zero] * (cap + 1))
            continue
        per_component = [sorted(col, reverse=True) for col in zip(*future)]
        layers_sorted.append([tuple(sum(col[:k]) for col in per_component)
                              for k in range(cap + 1)])

    def test(current):
        return feasible_signs(current[:size], current[size:])

    def dfs(start, remaining, current, profile):
        result = test(current)
        if result:
            return tuple(profile), blend(poly, result)
        if not remaining or not test(add(current, layers_sorted[start][remaining])):
            return None
        for i in range(start, len(options)):
            if not test(add(current, layers_sorted[i][remaining])):
                break
            index, alternatives = options[i]
            for name, change in alternatives:
                answer = dfs(i + 1, remaining - 1, add(current, change),
                             [*profile, (index, name)])
                if answer:
                    return answer
        return None

    return dfs(0, cap, base, [])


def unlimited_profile(layers, old, poly):
    """Test all independent dataset templates using exact suffix upper bounds."""
    size = len(poly)
    options = []
    for idx, alternatives in enumerate(layers):
        undominated = [(value, names[0]) for value, names in alternatives
                       if not any(value != rival and all(x <= y for x, y in zip(value, rival))
                                  for rival, _ in alternatives)]
        options.append((idx, undominated))
    options.sort(key=lambda option: len(option[1]))
    upper = [(0,) * len(old)]
    for _, possible in reversed(options):
        upper.append(add(upper[-1], tuple(map(max, zip(*(val for val, _ in possible))))))
    upper.reverse()
    assignment = [None] * len(layers)

    def test(current):
        return feasible_signs(current[:size], current[size:])

    def dfs(index, current):
        if index == len(options):
            signs = test(current)
            return (tuple(assignment), blend(poly, signs)) if signs else None
        if not test(add(current, upper[index])):
            return None
        idx, possible = options[index]
        for value, name in possible:
            assignment[idx] = name
            answer = dfs(index + 1, add(current, value))
            if answer:
                return answer
        return None

    return dfs(0, old)


def profile_minimum(layers, old_rows, poly, endpoints):
    old = tuple(x for row in projected_pair(poly, old_rows) for x in row)
    d = len(layers)
    for cap in range(min(1, d - 1) + 1):
        for default in endpoints:
            answer = capped_profile(layers, old, poly, default, cap)
            if answer:
                changes, witness = answer
                choices = dict(changes)
                return cap, tuple(choices.get(i, default) for i in range(d)), witness
    answer = unlimited_profile(layers, old, poly)
    if answer is None:
        return None
    assignment, witness = answer
    upper = d - max(Counter(assignment).values())
    for cap in range(2, upper):
        for default in endpoints:
            answer = capped_profile(layers, old, poly, default, cap)
            if answer:
                changes, witness = answer
                choices = dict(changes)
                return cap, tuple(choices.get(i, default) for i in range(d)), witness
    return upper, assignment, witness


def template_rows(counts, edge, endpoints, domain):
    return [{template: tuple(transform(block[:, template, a] - block[:, template, b], domain)[0]
                             for a, b in edge) for template in endpoints}
            for block in counts]


def direct_template_counts(blocks, endpoints):
    """Recompute each block's template increment by adding and reranking its row."""
    all_counts = []
    for block in blocks:
        panel = block[:, :, endpoints]
        old = rerank(panel)
        effects = []
        for template in endpoints:
            appended = np.concatenate((panel, block[:, :, template:template + 1]), axis=2)
            effects.append(rerank(appended)[:, :-1] - old)
        all_counts.append(np.asarray(effects).transpose(1, 0, 2))
    return all_counts


def enumerate_short_profiles(by_dataset, base, restrictions):
    """Independently scan all labeled profiles through one exception when necessary."""
    region = clip_independent(restrictions)
    if not region:
        return None, 0
    names = tuple(by_dataset[0])
    fixed = {name: tuple(sum_vectors([base[j], *(b[name][j] for b in by_dataset)])
                         for j in range(2)) for name in names}
    count = 0

    def visit(rows):
        nonlocal count
        count += 1
        # Failure of one loss form alone on all vertices excludes the profile.
        if any(max(dot(row, w) for w in region) < 0 for row in rows):
            return False
        return bool(clip_independent(restrictions + list(rows)))

    for rows in fixed.values():
        if visit(rows):
            return 0, count
    for block in by_dataset:
        for default, alternate in permutations(names, 2):
            rows = tuple(add(fixed[default][j], subtract(block[alternate][j], block[default][j]))
                         for j in range(2))
            if visit(rows):
                return 1, count
    return None, count


def verify_search():
    """Cross-check caps of all sizes on small signed instances by full enumeration."""
    from itertools import product
    from random import Random

    random = Random(73019)
    for _ in range(180):
        d, g = random.randrange(1, 6), random.randrange(1, 5)
        names = tuple(range(random.randrange(2, 5)))

        def row():
            return tuple(random.randrange(-5, 6) for _ in range(g))

        constraints = [tuple([1] * g)] + [row() for _ in range(random.randrange(3))]
        poly = weight_vertices(constraints)
        assert set(poly) == set(clip_independent(constraints))
        if not poly:
            continue
        base = [row(), row()]
        templates = [{name: (row(), row()) for name in names} for _ in range(d)]
        found = profile_minimum(project_templates(templates, poly), base, poly, names)
        best = d
        for assignment in product(names, repeat=d):
            cap = d - max(Counter(assignment).values())
            if cap >= best:
                continue
            rows = [sum_vectors([base[j], *(templates[i][name][j]
                                           for i, name in enumerate(assignment))])
                    for j in range(2)]
            if clip_independent(constraints + rows):
                best = cap
        assert (found[0] if found else d) == best


def duplicate_check(blocks, names, entrant, edge, assignment, w, n, actual, same_weight):
    endpoints = [i for i in range(len(names)) if i != entrant]
    old, new, restored = 0, 0, 0
    for block, template in zip(blocks, assignment):
        panel = block[:, :, endpoints]
        extended = np.concatenate((panel, block[:, :, template:template + 1]), axis=2)
        old = old + rerank(panel)
        new = new + rerank(extended)[:, :-1]
        restored = restored + rerank(block)[:, endpoints]
    for a, b in edge:
        ca, cb = endpoints.index(a), endpoints.index(b)
        old_gap = dot(w, map(int, old[:, cb] - old[:, ca]))
        new_gap = dot(w, map(int, new[:, cb] - new[:, ca]))
        assert 4 * old_gap >= n * sum(w)
        if actual:
            assert dot(w, map(int, restored[:, cb] - restored[:, ca])) < 0
        else:
            assert new_gap <= 0
            if same_weight:
                assert dot(w, map(int, restored[:, cb] - restored[:, ca])) <= 0


def csv_out(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reference_records(path):
    if path is None:
        return None
    with path.open(newline="", encoding="utf-8") as source:
        return {(row["view"], row["entrant"], row["space"], row["rule"]): row
                for row in csv.DictReader(source) if row["margin"] == "1/4" and not row["exit"]}


def audit(config):
    references = reference_records(config.reference)
    events, rosters = [], []
    checked_short_profiles = 0
    if config.verify:
        verify_search()
    for view, names, criteria, blocks in load_views(config.inputs):
        counts = [ahead(block) for block in blocks.values()]
        n = sum(map(len, blocks.values()))
        total = sum(counts)
        full = total.sum(axis=1)
        if config.verify:
            assert np.array_equal(full, sum(rerank(block) for block in blocks.values()))
        for entrant in range(len(names)):
            endpoints = tuple(i for i in range(len(names)) if i != entrant)
            old = full - total[:, entrant, :]
            independent_counts = None
            if config.verify:
                assert np.array_equal(old[:, endpoints],
                                      sum(rerank(block[:, :, endpoints]) for block in blocks.values()))
            for domain in DOMAINS:
                eligible, edges = old_and_observed(full, old, endpoints, n, domain, config.verify)
                for rule in ("weak", "strict"):
                    qualified = [p for p, q in eligible.items() if rule == "weak" or any(
                        dot(transform(full[:, p[0]] - full[:, p[1]], domain)[0], w) > 0
                        for w in weight_vertices([q, transform(full[:, p[0]] - full[:, p[1]], domain)[0]]))]
                    observed = [e for e, polys in edges.items() if rule == "weak" or polys[3]]
                    fingerprint = direction_hash(qualified, observed)
                    if references is not None:
                        ref = references.pop((view, names[entrant], domain, rule))
                        assert fingerprint == ref["decisions_sha256"]
                        assert len(observed) == int(ref["simultaneous_update_checks"])
                    rosters.append(dict(view=view, entrant=names[entrant], domain=domain, rule=rule,
                                        marginal_losses=len(qualified), observed_events=len(observed),
                                        decisions_sha256=fingerprint))
                if config.verify and edges and independent_counts is None:
                    independent_counts = direct_template_counts(blocks.values(), endpoints)
                    for direct, count in zip(independent_counts, counts):
                        assert np.array_equal(direct, count[:, endpoints, :][:, :, endpoints])
                for edge, (poly_old, poly_actual, actual_rows, strict) in edges.items():
                    assert strict
                    (a, b), (c, d) = edge
                    base = tuple(transform(old[:, i] - old[:, j], domain)[0] for i, j in edge)
                    template = template_rows(counts, edge, endpoints, domain)
                    # Output a strict observed witness by summing all actual boundary vertices.
                    w_obs = weights(primitive(sum_vectors(poly_actual)), domain, len(criteria))
                    duplicate_check(blocks.values(), names, entrant, edge,
                                    (endpoints[0],) * len(blocks), w_obs, n, True, False)
                    for mode, poly in zip(MODES, (poly_old, poly_actual)):
                        layers = project_templates(template, poly)
                        outcome = profile_minimum(layers, base, poly, endpoints)
                        if config.verify:
                            restrictions = [eligible[edge[0]], eligible[edge[1]]]
                            if mode == MODES[1]:
                                restrictions += actual_rows
                            direct = template_rows(independent_counts, tuple(
                                (endpoints.index(i), endpoints.index(j)) for i, j in edge),
                                tuple(range(len(endpoints))), domain)
                            shallow, checked = enumerate_short_profiles(direct, base, restrictions)
                            checked_short_profiles += checked
                            expected = outcome[0] if outcome is not None and outcome[0] <= 1 else None
                            assert shallow == expected, (view, entrant, domain, mode, edge)
                        data = dict(view=view, entrant=names[entrant], domain=domain, mode=mode,
                                    left_a=names[a], left_b=names[b], right_a=names[c], right_b=names[d],
                                    criteria=json.dumps(criteria, ensure_ascii=False),
                                    observed_weights=json.dumps(w_obs), minimum_exceptions="",
                                    template_weights="", dataset_templates="")
                        if outcome:
                            minimum, assignment, witness = outcome
                            w = weights(witness, domain, len(criteria))
                            duplicate_check(blocks.values(), names, entrant, edge,
                                            assignment, w, n, False, mode == MODES[1])
                            data.update(minimum_exceptions=minimum, template_weights=json.dumps(w),
                                        dataset_templates=json.dumps(dict(zip(blocks, (names[i] for i in assignment))),
                                                                     ensure_ascii=False))
                        events.append(data)
        print(view, Counter(e["domain"] for e in events if e["view"] == view and e["mode"] == MODES[0]), flush=True)
    if references is not None:
        assert not references
    summary = []
    for view in ("all", *(f"{family}_{size}" for family in FAMILIES for size in (100, 5000))):
        for domain in DOMAINS:
            for mode in MODES:
                rows = [e for e in events if e["domain"] == domain and e["mode"] == mode
                        and (view == "all" or e["view"] == view)]
                absolute = Counter(e["minimum_exceptions"] for e in rows)
                if view == "all":
                    assert len(rows) == EXPECTED_EVENTS[DOMAINS.index(domain)]
                summary.append(dict(view=view, domain=domain, mode=mode, observed_events=len(rows),
                                    rosters_with_observed_pair=len({(e["view"], e["entrant"]) for e in rows}),
                                    covered_fixed=absolute[0], covered_one=absolute[0] + absolute[1],
                                    covered_two=sum(absolute[i] for i in range(3)),
                                    covered_datasetwise=len(rows) - absolute[""],
                                    minimum_histogram=json.dumps(dict(sorted(
                                        (str(i) if i != "" else "uncovered", v) for i, v in absolute.items())))))
    csv_out(config.output / "events.csv", events)
    csv_out(config.output / "rosters.csv", rosters)
    csv_out(config.output / "summary.csv", summary)
    verification = dict(observed_decision_rows=len(rosters),
                        matched_frozen_decision_rows=len(rosters) if config.reference else 0,
                        independently_checked_event_modes=len(events) if config.verify else 0,
                        independently_checked_fixed_or_one_exception_profiles=checked_short_profiles,
                        synthetic_search_checks=180 if config.verify else 0,
                        directly_reranked_observed_witnesses=len(events) // len(MODES),
                        directly_reranked_template_witnesses=sum(e["minimum_exceptions"] != "" for e in events))
    (config.output / "verification.json").write_text(json.dumps(verification, indent=2) + "\n",
                                                       encoding="utf-8")
    for row in summary[:6]:
        print(row, flush=True)
    print(verification, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference", type=Path, help="Optional frozen reentry/updates.csv")
    parser.add_argument("--verify", action="store_true", help="Compare weight vertices and old ranks independently")
    config = parser.parse_args()
    assert not config.output.exists(), "Use a new output directory."
    config.output.mkdir(parents=True)
    audit(config)

