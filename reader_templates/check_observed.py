"""Verify alternative-optimum witnesses directly from archived criterion ranks."""
from collections import defaultdict
import csv
from fractions import Fraction
from itertools import combinations, permutations
import json
from pathlib import Path
import subprocess

import numpy as np

from argparse import ArgumentParser
parser = ArgumentParser(description=__doc__)
for key in ['inputs', 'graphs', 'work']:
    parser.add_argument('--'+key, type=Path, required=True)
cfg = parser.parse_args()
qa = Path(__file__).resolve().parent
bundle = qa.parent
work = cfg.work.resolve()
work.mkdir(exist_ok=True,parents=True)
outputs = cfg.graphs.resolve()

def ranks(raw):
    return (raw[..., None, :] < raw[..., :, None]).sum(axis=-1)


def view_data(view):
    meta = json.loads((bundle / "results" / (view + ".json")).read_text())
    names, criteria = meta["names"], meta["criteria"]
    required = set(names) | ({"CPA"} if view.startswith("genetic") else set())
    family, top = view.rsplit("_", 1)
    cases = defaultdict(dict)
    with (cfg.inputs / f"{family}_performance_top{top}.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            observations = cases[row["DataSet"], row["op"]]
            name = row["method"]
            assert name in required and name not in observations
            observations[name] = [int(row[c]) for c in criteria]
    datasets = defaultdict(list)
    for (dataset, _), values in cases.items():
        if set(values) == required:
            datasets[dataset].append([values[m] for m in names])
    return names, criteria, tuple(np.array(datasets[k]).transpose(0, 2, 1) for k in sorted(datasets))


def lead(totals, pairs):
    a, b = np.asarray(pairs).T
    return (totals[..., b] - totals[..., a]).swapaxes(-1, -2)


def qualified_point_lists(qualify):
    for q in qualify:
        points = [tuple(1 if j == i else 0 for j in range(len(q)))
                  for i in np.flatnonzero(q >= 0)]
        for i, j in combinations(range(len(q)), 2):
            if q[i] * q[j] >= 0:
                continue
            points.append(tuple(abs(int(q[j])) if k == i else abs(int(q[i])) if k == j else 0
                                for k in range(len(q))))
        yield np.array(points)


def losing(post, qualify, strict=False):
    all_hits = []
    for idx, points in enumerate(qualified_point_lists(qualify)):
        value = np.min(post[:, idx] @ points.T, axis=1)
        all_hits.append((value < 0) if strict else (value <= 0))
    return np.array(all_hits).T


def edges(hit):
    witnesses = [set(np.flatnonzero(v)) for v in hit.T]
    return {(i, j) for i, j in combinations(range(len(witnesses)), 2)
            if not witnesses[i].isdisjoint(witnesses[j])}


def check_upper(count, conflicts, candidate):
    query = f"{count} {len(conflicts)} {len(candidate)}\n"
    query += "".join(f"{a} {b}\n" for a, b in sorted(conflicts))
    query += " ".join(map(str, candidate)) + "\n"
    proof = subprocess.run([str(outputs / "bound")], input=query, text=True, check=True,
                           capture_output=True)
    assert int(proof.stdout.split()[0]) == len(candidate)
    return int(proof.stdout.split()[1])


from collections import Counter

csvrows = {}
with (bundle / "reader_templates/held.csv").open(newline="") as stream:
    for row in csv.DictReader(stream):
        key = row.pop("view"), row.pop("entrant")
        assert key not in csvrows
        csvrows[key] = {field: int(value) for field, value in row.items()}

diagnostics = {}
with (qa / "ties.csv").open(newline="") as stream:
    diagnostics = {(r["view"], r["entrant"]): r for r in csv.DictReader(stream)}
assert len(csvrows) == len(diagnostics) == 142

totals = Counter()
for view in dict.fromkeys(key[0] for key in csvrows):
    names, criteria, full = view_data(view)
    assert names == sorted(names)
    n = sum(map(len, full))
    full_scores = sum(ranks(raw).sum(axis=0) for raw in full)
    # Count distinct placements as ordinal positions across case/criterion cells.
    # Dataset-local equivalence classes are enough: a complete placement is its
    # sequence of per-dataset equivalence class identifiers.
    profile_classes = tuple(tuple(np.unique(np.moveaxis(raw, -1, 0), axis=0, return_inverse=True)[1])
                            for raw in full)
    for withheld in range(-1, len(names)):
        positions = [i for i in range(len(names)) if i != withheld]
        models = len(positions)
        enumerated = models + len(full) * models * (models - 1)
        constant = [tuple(classes[pos] for classes in profile_classes) for pos in positions]
        profiles = set(constant)
        for i, j in permutations(range(models), 2):
            for d in range(len(full)):
                insert = constant[i][:d] + (constant[j][d],) + constant[i][d + 1:]
                profiles.add(insert)
        if withheld == -1:
            totals["full_profile_labels"] += enumerated
            totals["full_distinct_profiles"] += len(profiles)
            continue
        totals["held_profile_labels"] += enumerated
        totals["held_distinct_profiles"] += len(profiles)
        observed_key = view, names[withheld]
        references = csvrows[observed_key]
        diagnostic = diagnostics[observed_key]
        assert references["profiles"] == enumerated
        before = sum(ranks(raw[..., positions]).sum(axis=0) for raw in full)
        all_pairs = list(permutations(range(models), 2))
        before = lead(before, all_pairs)
        qualified = (4 * before >= n).any(axis=1)
        qualify = 4 * before[qualified] - n
        pairs = [pair for pair, present in zip(all_pairs, qualified) if present]
        post = lead(full_scores[..., positions], pairs)
        strict_loss = losing(post[None], qualify, strict=True)[0]
        losses = losing(post[None], qualify)[0]
        actual = set(combinations(map(int, np.flatnonzero(losses)), 2))
        strict = set(combinations(map(int, np.flatnonzero(strict_loss)), 2))
        strict_both = set(combinations(map(int, np.flatnonzero(strict_loss & (qualify > 0).any(axis=1))), 2))
        archived = json.loads((outputs / f"{view}_{withheld}.json").read_text())
        assert actual == set(map(tuple, archived["actual"]))
        assert len(actual) == references["observed"] == len(strict)
        assert int(bool(actual)) == references["affected"]
        for policy in ("fixed", "exception"):
            G = set(map(tuple, archived[policy]["edges"]))
            chosen = archived[policy]["selected"]
            selected_pairs = set(combinations(sorted(chosen), 2))
            assert not selected_pairs & G
            assert len(selected_pairs & actual) == references[policy + "_exposed"]
            assert len(G & actual) == references[policy + "_captured"]
            assert not int(diagnostic[policy + "_every"])
            if selected_pairs & actual:
                # For purported Every=0, an exact upper-bound run without an
                # a priori independent list also provides an equality check.
                query = f"{len(pairs)} {len(G | actual)} 0\n"
                query += "".join(f"{a} {b}\n" for a, b in sorted(G | actual)) + "\n"
                check = subprocess.run([str(outputs / "bound")], input=query, text=True,
                                       capture_output=True)
                assert check.returncode == 1 and int(check.stdout.split()[0]) == len(chosen)
        totals.update(observed_edges=len(actual), strict_loss_edges=len(strict),
                      strict_loss_and_qualification_edges=len(strict_both),
                      rosters_with_observed=int(bool(actual)),
                      eligible_rosters=1)

log = json.dumps(dict(totals), indent=2) + "\n"
print(log, end="")
(work / "holdout_metrics.json").write_text(log)

