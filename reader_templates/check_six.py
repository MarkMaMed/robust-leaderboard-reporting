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


findings = []
for item in json.loads((qa / "alternate_exception.json").read_text()):
    view, entrant = item["view"], item["entrant"]
    names, criteria, full = view_data(view)
    withheld = names.index(entrant)
    positions = [i for i in range(len(names)) if i != withheld]
    names_by_position = [names[i] for i in positions]
    established = tuple(raw[..., positions] for raw in full)
    n = sum(map(len, established))
    original = sum(ranks(raw).sum(axis=0) for raw in established)
    all_pairs = list(permutations(range(len(positions)), 2))
    original_leads = lead(original, all_pairs)
    eligible = np.any(4 * original_leads >= n, axis=-1)
    pairs = [pair for pair, present in zip(all_pairs, eligible) if present]
    original_leads = original_leads[eligible]
    qualification = 4 * original_leads - n
    real_update = sum(ranks(raw).sum(axis=0) for raw in full)[..., positions]
    real_leads = lead(real_update, pairs)
    real = set(combinations(map(int, np.flatnonzero(losing(real_leads[None], qualification)[0])), 2))
    strict = set(combinations(map(int, np.flatnonzero(losing(real_leads[None], qualification, True)[0])), 2))

    # Add each template explicitly to each case rather than adding incidence counts.
    by_dataset = np.array([
        [ranks(np.concatenate((raw, raw[..., t:t + 1]), axis=-1))[..., :-1].sum(axis=0)
         for t in range(len(positions))]
        for raw in established
    ])
    fixed = by_dataset.sum(axis=0)
    profiles = [*fixed]
    for dataset in by_dataset:
        for base, exception in permutations(range(len(positions)), 2):
            profiles.append(fixed[base] - dataset[base] + dataset[exception])
    hypothetical = edges(losing(lead(np.array(profiles), pairs), qualification))
    archived = json.loads((outputs / f"{view}_{withheld}.json").read_text())
    assert hypothetical == set(map(tuple, archived["exception"]["edges"]))
    assert real == set(map(tuple, archived["actual"]))
    assert item["frozen"] == archived["exception"]["selected"]
    assert len(set(item["alternative"])) == len(item["alternative"]) == item["chosen_length"]
    old_list, new_list = [set(combinations(sorted(item[key]), 2)) for key in ("frozen", "alternative")]
    assert not (old_list | new_list) & hypothetical
    assert not old_list & real
    edge = tuple(item["exposed_edge"])
    assert edge in new_list & strict
    bound_nodes = check_upper(len(pairs), hypothetical, item["alternative"])

    mapped_weights = []
    for claim, witness in zip(edge, item["witnesses"], strict=True):
        a, b = pairs[claim]
        assert witness["comparison"] == [names_by_position[a], names_by_position[b]]
        weights = witness["weight"]
        assert len(weights) == len(criteria) and min(weights) >= 0 and sum(weights) > 0
        before = Fraction(sum(w * int(v) for w, v in zip(weights, original_leads[claim])),
                          n * sum(weights))
        after = Fraction(sum(w * int(v) for w, v in zip(weights, real_leads[claim])),
                         n * sum(weights))
        assert before == Fraction(witness["before"]) >= Fraction(1, 4)
        assert after == Fraction(witness["after"]) < 0
        # Add a small positive mass on the best qualifying axis.  Scaling the
        # boundary witness preserves its sign for sufficiently small added mass.
        top_axis = int(np.argmax(original_leads[claim]))
        best_axis_lead = Fraction(int(original_leads[claim, top_axis]), n)
        assert best_axis_lead > Fraction(1, 4)
        s = sum(w * int(v) for w, v in zip(weights, real_leads[claim]))
        scale = max(0, int(real_leads[claim, top_axis])) // (-s) + 1
        interior = [scale * w + (j == top_axis) for j, w in enumerate(weights)]
        raised = Fraction(sum(w * int(v) for w, v in zip(interior, original_leads[claim])),
                          n * sum(interior))
        stayed_negative = Fraction(sum(w * int(v) for w, v in zip(interior, real_leads[claim])),
                                    n * sum(interior))
        assert raised > Fraction(1, 4) and stayed_negative < 0
        mapped_weights.append(dict(comparison=witness["comparison"],
                                   criterion_weights={c: w for c, w in zip(criteria, weights) if w},
                                   before=str(before), after=str(after),
                                   best_axis_lead=str(best_axis_lead),
                                   strict_weights={c: w for c, w in zip(criteria, interior) if w},
                                   strict_before=str(raised), strict_after=str(stayed_negative)))
        print(" / ".join(witness["comparison"]), interior, raised, stayed_negative, flush=True)
    findings.append(dict(view=view, held_out=entrant, cases=n, profiles=len(profiles),
                         size=item["chosen_length"], strict_alternative_conflicts=len(new_list & strict),
                         bound_nodes=bound_nodes, witnesses=mapped_weights))
    print(view, entrant, "optimum", item["chosen_length"], "strict conflicts",
          len(new_list & strict), "upper-bound nodes", bound_nodes, flush=True)

(work / "six_results.json").write_text(json.dumps(findings, indent=2) + "\n")

