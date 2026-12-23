#!/usr/bin/env python3
"""Independently replay cross-reader finite-template rankings and optimum ties."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader, DictWriter
from fractions import Fraction
from itertools import combinations, permutations
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


VIEWS = tuple(f"{family}_{top}" for family in (
    "cellular_iid", "cellular_ood", "chemical_combo", "chemical_single",
    "genetic_combo", "genetic_single",
) for top in (100, 5000))
MODELS = ("fixed", "exception")


def check(condition, text):
    if not condition:
        raise ValueError(text)


def read_groups(bundle, inputs, tag):
    meta = json.loads((bundle / "results" / f"{tag}.json").read_text())
    names = meta["names"]
    metrics = meta["criteria"]
    required = set(names) | ({"CPA"} if tag.startswith("genetic") else set())
    family, top = tag.rsplit("_", 1)
    groups = defaultdict(dict)
    with (inputs / f"{family}_performance_top{top}.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in DictReader(stream):
            by_method = groups[row["DataSet"], row["op"]]
            name = row["method"]
            check(name in required and name not in by_method, f"{tag}: unexpected or repeated method")
            by_method[name] = tuple(int(row[key]) for key in metrics)
    datasets = defaultdict(list)
    for (dataset, op), observations in sorted(groups.items()):
        if observations.keys() == required:
            datasets[dataset].append([observations[name] for name in names])
    check(sum(map(len, datasets.values())) == meta["summary"]["n"], f"{tag}: case total differs")
    return names, tuple(np.array(datasets[key], dtype=np.int64).transpose(0, 2, 1)
                        for key in sorted(datasets))


def ranks(values):
    """Competition ranks starting at 0, from an explicit sorted roster."""
    order = np.argsort(values, axis=-1, kind="stable")
    sorted_values = np.take_along_axis(values, order, axis=-1)
    new_run = np.concatenate((np.ones_like(sorted_values[..., :1], dtype=bool),
                              np.diff(sorted_values, axis=-1) != 0), axis=-1)
    first = np.maximum.accumulate(np.where(new_run, np.arange(values.shape[-1]), 0), axis=-1)
    result = np.empty_like(first)
    np.put_along_axis(result, order, first, axis=-1)
    return result


def scenario_scores(groups):
    old = sum(ranks(group).sum(axis=0) for group in groups)
    blocks = []
    for group in groups:
        cases, criteria, models = group.shape
        repeats = np.broadcast_to(group[:, :, None, :], (cases, criteria, models, models))
        joined = np.concatenate((repeats, group[:, :, :, None]), axis=-1)
        reconstructed = ranks(joined)[:, :, :, :-1].sum(axis=0).transpose(1, 0, 2)
        blocks.append(reconstructed)
    constants = sum(blocks)
    templates = list(permutations(range(len(constants)), 2))
    a, b = map(np.asarray, zip(*templates))
    exceptions = [constants[a] + block[b] - block[a] for block in blocks]
    return old, np.concatenate([constants, *exceptions], axis=0)


def extract_leads(scores, pairs):
    return (scores[..., pairs[:, 1]] - scores[..., pairs[:, 0]]).swapaxes(-1, -2)


def corners(q):
    """Construct vertex weights of the qualification halfspace on the simplex."""
    g = len(q)
    result = []
    for i in range(g):
        if q[i] >= 0:
            axis = [0] * g
            axis[i] = 1
            result.append(axis)
    for i, j in combinations(range(g), 2):
        if q[i]*q[j] < 0:
            edge = [0] * g
            edge[i], edge[j] = abs(q[j]), abs(q[i])
            result.append(edge)
    return np.asarray(result, dtype=np.int64)


def minima(qualification, changes):
    check(int(np.max(np.abs(qualification), initial=0)) * len(qualification[0])
          * int(np.max(np.abs(changes), initial=0)) < 2**62, "integer product bound exceeded")
    lowers = np.empty(changes.shape[:-1], dtype=np.int64)
    for v, slack in enumerate(qualification.tolist()):
        weights = corners(slack)
        lowers[:, v] = np.min(changes[:, v, :] @ weights.T, axis=1)
    return lowers


def cross_graph(hit):
    packed = np.packbits(hit.T, axis=1, bitorder="little")
    reverse = [int.from_bytes(row.tobytes(), "little") for row in packed]
    return {(a, b) for a, b in combinations(range(len(reverse)), 2) if reverse[a] & reverse[b]}


def decode_edges(items, size):
    edges = set()
    for e in items:
        a, b = e
        check(type(a) is int and type(b) is int and 0 <= a < b < size and (a, b) not in edges,
              f"malformed graph edge {e}")
        edges.add((a, b))
    return edges


def subset(edges, vertices):
    index = {v: i for i, v in enumerate(vertices)}
    return {(index[a], index[b]) for a, b in edges if a in index and b in index}


def exact_size(binary, n, edges, lower=()):
    data = [f"{n} {len(edges)} {len(lower)}"]
    data.extend(f"{a} {b}" for a, b in sorted(edges))
    data.append(" ".join(map(str, lower)))
    proc = subprocess.run([str(binary)], text=True, input="\n".join(data) + "\n",
                          capture_output=True)
    answer = proc.stdout.split()
    check(proc.returncode in (0, 1) and len(answer) == 2 and answer[0].isdigit(), proc.stderr)
    return int(answer[0])


def exposure(binary, n, roster, future, chosen):
    """Whether any or every maximum independent set contains an observed edge."""
    k = len(chosen)
    safe_chosen = all(a not in chosen or b not in chosen for a, b in future)
    every = False if safe_chosen else exact_size(binary, n, roster | future) < k
    eligible = []
    neighbors = [set() for _ in range(n)]
    for a, b in roster:
        neighbors[a].add(b)
        neighbors[b].add(a)
    for a, b in sorted(future - roster):
        candidates = sorted(set(range(n)) - neighbors[a] - neighbors[b] - {a, b})
        if len(candidates) >= k-2:
            if exact_size(binary, len(candidates), subset(roster, candidates)) == k-2:
                eligible.append((a, b))
    return eligible, every


def force_edge(binary, size, edges, edge, target):
    """Build a concrete optimum containing both endpoints of a given real edge."""
    neighbors = [set() for _ in range(size)]
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    a, b = edge
    selected = [a, b]
    candidates = sorted(set(range(size)) - neighbors[a] - neighbors[b] - {a, b})
    while len(selected) < target:
        v = candidates.pop(0)
        reduced = [i for i in candidates if i not in neighbors[v]]
        if (len(reduced) >= target-len(selected)-1
                and exact_size(binary, len(reduced), subset(edges, reduced)) >= target-len(selected)-1):
            selected.append(v)
            candidates = reduced
    check(all(e not in edges for e in combinations(sorted(selected), 2)), "constructed list is invalid")
    return sorted(selected)


def independent(doc, key, edges, binary, v, label):
    listed = doc[key]["selected"]
    check(type(listed) is list and all(type(x) is int and 0 <= x < v for x in listed),
          f"{label}: invalid selected list")
    chosen = set(listed)
    check(len(chosen) == len(listed) and all(e not in edges for e in combinations(sorted(chosen), 2)),
          f"{label}: selected list is not independent")
    check(decode_edges(doc[key]["edges"], v) == edges, f"{label}: graph mismatch")
    check(exact_size(binary, v, edges, listed) == len(listed), f"{label}: list is not optimal")
    return chosen


def unit(task):
    bundle, inputs, output, verifier, refs, tag = task
    names, groups = read_groups(bundle, inputs, tag)
    held_out_scores = sum(ranks(group).sum(axis=0) for group in groups)
    n = sum(map(len, groups))
    all_rows, held_rows, sensitivity, alternatives = [], [], [], []
    for held in range(-1, len(names)):
        label = f"{tag}/{held}"
        roster = [i for i in range(len(names)) if i != held]
        current = tuple(group[:, :, roster] for group in groups)
        old, raw = scenario_scores(current)
        candidates = np.asarray(list(permutations(range(len(roster)), 2)))
        qualifies = 4 * extract_leads(old, candidates) - n
        present = (qualifies >= 0).any(axis=1)
        pairs = candidates[present]
        qualifies = qualifies[present]
        losses = minima(qualifies, extract_leads(raw, pairs)) <= 0
        edges = dict(fixed=cross_graph(losses[:len(roster)]), exception=cross_graph(losses))
        report = dict(view=tag, entrant="" if held < 0 else names[held], eligible=len(pairs), profiles=len(raw))
        doc = json.loads((output / f"{tag}_{held}.json").read_text())
        picked = {}
        for key in MODELS:
            chosen = independent(doc, key, edges[key], verifier, len(pairs), label)
            picked[key] = chosen
            report[key+"_edges"] = len(edges[key])
            report[key+"_length"] = len(chosen)
        check(edges["fixed"] <= edges["exception"], f"{label}: exception does not include baseline")
        if held < 0:
            report.update({key+"_common": int(refs[key+"_max"]) for key in MODELS})
            all_rows.append(report)
            continue
        observed_leads = extract_leads(held_out_scores[:, roster], pairs)
        ground = minima(qualifies, observed_leads[None])
        observed = cross_graph(ground <= 0)
        strict = cross_graph(ground < 0)
        check(decode_edges(doc["actual"], len(pairs)) == observed, f"{label}: observed graph differs")
        report.update(observed=len(observed), affected=int(bool(observed)))
        extra = dict(view=tag, entrant=names[held], strictly_observed=len(strict),
                     strict_affected=int(bool(strict)))
        for key in MODELS:
            chosen = picked[key]
            captured = observed & edges[key]
            exposed = sum(a in chosen and b in chosen for a, b in observed)
            report.update({key+"_captured": len(captured), key+"_exposed": exposed,
                           key+"_violations": int(exposed > 0)})
            strict_exposed = sum(a in chosen and b in chosen for a, b in strict)
            possible, necessary = exposure(verifier, len(pairs), edges[key], observed, chosen)
            check(bool(possible) or not exposed, f"{label}: current exposure missing from tie audit")
            check(not necessary or bool(possible), f"{label}: inconsistent necessity")
            # All exposure-capable realized edges can be tested for strictness
            # by subset because the hypothetical graph and optimum stay fixed.
            extra.update({key+"_strict_captured":len(strict & edges[key]),
                          key+"_strict_exposed":strict_exposed,
                          key+"_strict_violations":int(strict_exposed > 0),
                          key+"_some":int(bool(possible)), key+"_every":int(necessary),
                          key+"_some_strict":int(any(e in strict for e in possible)),
                          key+"_possible_edges":len(possible)})
            if possible:
                a, b = possible[0]
                extra[key+"_example"] = json.dumps([
                    [names[roster[s]] for s in pairs[a]],
                    [names[roster[s]] for s in pairs[b]],
                ], separators=(",", ":"))
            else:
                extra[key+"_example"] = ""
            if key == "exception" and possible:
                edge = possible[0]
                alternative = force_edge(verifier, len(pairs), edges[key], edge, len(chosen))
                witnesses = []
                for v in edge:
                    a, b = (names[roster[i]] for i in pairs[v])
                    w = next(w for w in corners(qualifies[v].tolist())
                             if int(w @ observed_leads[v]) < 0)
                    denominator = n * int(w.sum())
                    before = Fraction(int(w @ (old[:, pairs[v,1]] - old[:, pairs[v,0]])),
                                      denominator)
                    after = Fraction(int(w @ observed_leads[v]), denominator)
                    check(before >= Fraction(1, 4) and after < 0, "bad actual witness")
                    witnesses.append(dict(comparison=[a, b], weight=w.tolist(),
                                          before=str(before), after=str(after)))
                alternatives.append(dict(view=tag, entrant=names[held], chosen_length=len(chosen),
                                         frozen=doc[key]["selected"], exposed_edge=list(edge),
                                         alternative=alternative, witnesses=witnesses))
        held_rows.append(report)
        sensitivity.append(extra)
    return all_rows, held_rows, sensitivity, alternatives


def compare_csv(path, rows):
    with path.open(newline="") as file:
        archived = list(DictReader(file))
    check(len(rows) == len(archived), f"{path.name}: row count differs")
    for a, b in zip(rows, archived):
        fields = [key for key in set(a) | set(b) if str(a.get(key)) != b.get(key)]
        check(not fields, f"{path.name}: {a['view']}/{a['entrant']} mismatch {fields}")


def totals(rows):
    return dict(sum_counters(rows))


def sum_counters(rows):
    counter = Counter()
    for row in rows:
        counter.update({key: value for key, value in row.items() if type(value) is int})
    return counter


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ("bundle", "inputs", "output", "work"):
        parser.add_argument("--" + arg, type=lambda x: Path(x).resolve(), required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(args.work)
    os.environ["TMP"] = str(args.work)
    os.environ["TEMP"] = str(args.work)
    with (args.bundle / "blocks/output/views.csv").open() as file:
        common = {r["view"]: r for r in DictReader(file)}
    with TemporaryDirectory(dir=args.work, prefix="bound-") as folder:
        binary = Path(folder) / "bound"
        subprocess.run([os.getenv("CXX", "g++"), "-O3", "-std=c++17",
                        str(args.bundle / "blocks/bound.cpp"), "-o", str(binary)], check=True)
        all_rows, held_rows, diagnostic, alternatives = [], [], [], []
        tasks = [(args.bundle, args.inputs, args.output, binary, common[tag], tag) for tag in VIEWS]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for full, held, details, exposed in pool.map(unit, tasks):
                print(f"{full[0]['view']}: full table and {len(held)} holdouts verified", flush=True)
                all_rows.extend(full)
                held_rows.extend(held)
                diagnostic.extend(details)
                alternatives.extend(exposed)
        compare_csv(args.output / "all.csv", all_rows)
        compare_csv(args.output / "held.csv", held_rows)
        check(len(all_rows) == 12 and len(held_rows) == 142, "unexpected run dimensions")
        with (args.work / "ties.csv").open("w", newline="") as file:
            writer = DictWriter(file, fieldnames=list(diagnostic[0]))
            writer.writeheader()
            writer.writerows(diagnostic)
        (args.work / "alternate_exception.json").write_text(json.dumps(alternatives, indent=2) + "\n")
        print("all", len(all_rows), totals(all_rows))
        print("held", len(held_rows), totals(held_rows))
        print("sensitivity", len(diagnostic), totals(diagnostic))


if __name__ == "__main__":
    main()

