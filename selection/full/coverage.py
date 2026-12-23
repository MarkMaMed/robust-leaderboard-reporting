"""Exact no-exit, equal-weight template coverage on twelve public ranking tables."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import csv
import gzip
from hashlib import sha256
import importlib.util
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

MODES = ("per_reader", "across_reader")
POLICIES = ("fixed", "exception")
EXPECTED_LENGTH = {("per_reader", "fixed"): 693, ("across_reader", "fixed"): 345,
                   ("per_reader", "exception"): 639, ("across_reader", "exception"): 342}


def load(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def archived_inputs(path, block, genetic):
    names, criteria = block["names"], block["criteria"]
    methods = set(names) | ({"CPA"} if genetic else set())
    cases = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            case = cases[row["DataSet"], row["op"]]
            method = row["method"]
            assert method in methods and method not in case
            case[method] = [int(row[criterion]) for criterion in criteria]
    datasets = defaultdict(list)
    for (dataset, _), rows in cases.items():
        if rows.keys() == methods:
            datasets[dataset].append([rows[m] for m in names])
    assert {d: len(rows) for d, rows in datasets.items()} == block["datasets"]
    assert sum(map(len, datasets.values())) == block["n"]
    return [np.array(datasets[d], dtype=np.int64).transpose(0, 2, 1) for d in sorted(datasets)]


def forms(ranks, block):
    # Strictly better counts implement competition ranking, including input ties.
    dataset_counts = np.stack([(r[..., None] > r[:, :, None, :]).sum(axis=0) for r in ranks])
    whole = dataset_counts.sum(axis=0)
    initial = whole.sum(axis=-1)
    count = len(block["names"])
    a, b = np.array(list(permutations(range(count), 2))).T
    qualification = 4 * (initial[:, b] - initial[:, a]).T - block["n"]
    eligible = (qualification >= 0).any(axis=1)
    first, second = a[eligible], b[eligible]
    assert np.column_stack((first, second)).tolist() == block["pairs"]
    district = (dataset_counts[:, :, second, :] - dataset_counts[:, :, first, :]).transpose(0, 3, 2, 1)
    full = district.sum(axis=0)
    original = (initial[:, second] - initial[:, first]).T
    ids = [(base, base, -1) for base in range(count)]
    ids.extend((a, b, d) for d in range(len(ranks)) for a, b in permutations(range(count), 2))
    assert list(map(list, ids)) == block["profiles"]
    increments = np.stack([full[a] if d == -1 else full[a] - district[d, a] + district[d, b]
                           for a, b, d in ids])
    return qualification[eligible], original[None] + increments


def across_edges(q, post):
    losses = np.zeros(post.shape[:2], dtype=bool)
    for i, vec in enumerate(q):
        lead = post[:, i, :]
        high, low = np.flatnonzero(vec > 0), np.flatnonzero(vec < 0)
        losses[:, i] = (lead[:, vec >= 0] <= 0).any(axis=1)
        losses[:, i] |= (lead[:, low, None] * vec[high] <= lead[:, None, high] * vec[low, None]).any(axis=(1, 2))
    edges = np.triu(losses.T @ losses, k=1)
    return set(zip(*map(list, np.nonzero(edges))))


def checked_graphs(template, block, across, reference, q, post):
    n = len(q)
    m = len(block["names"])
    assert template["pairs"] == block["pairs"] and template["names"] == block["names"]
    assert n == int(reference["eligible"]) and len(post) == int(reference["profiles"])
    fixed = template["results"]["addition"]["shared"]
    per_reader = {
        "fixed": (fixed["chosen"], {tuple(w[:2]) for w in fixed["witnesses"]}),
        "exception": (block["result"]["chosen"], {tuple(w[:2]) for w in block["witnesses"]}),
    }
    for a, b, drop, front, back, weights in fixed["witnesses"]:
        assert drop == -1 and front == back and front < m
        assert min(weights) >= 0 and sum(weights) > 0
        for v in (a, b):
            assert q[v] @ weights >= 0 and post[front, v] @ weights <= 0
    for a, b, profile, *weights in block["witnesses"]:
        assert 0 <= profile < len(post) and min(weights) >= 0 and sum(weights) > 0
        for v in (a, b):
            assert q[v] @ weights >= 0 and post[profile, v] @ weights <= 0
    across_reader = {policy: (across[policy]["selected"], set(map(tuple, across[policy]["edges"])))
                     for policy in POLICIES}
    assert per_reader["fixed"][1] <= per_reader["exception"][1]
    for policy, profiles in zip(POLICIES, (post[:m], post)):
        original, edges = across_reader[policy]
        assert len(original) == int(reference[policy + "_length"])
        assert len(edges) == int(reference[policy + "_edges"])
        assert edges == across_edges(q, profiles)
        original, common = per_reader[policy]
        assert len(original) == int(reference[policy + "_common"])
        assert common <= edges
    return {"per_reader": per_reader, "across_reader": across_reader}


def candidate(n, edges, qualified, vulnerable, length_target):
    # Last binary coordinate denotes a possible loss. The objective sets it
    # to one exactly when a selected direction has an erasing template.
    row_indexes, col_indexes, upper = [], [], []
    for a, b in sorted(edges):
        row_indexes.extend([len(upper)] * 2)
        col_indexes.extend((a, b))
        upper.append(1)
    for i in np.flatnonzero(vulnerable):
        row_indexes.extend([len(upper)] * 2)
        col_indexes.extend((i, n))
        upper.append(0)
    lower = [-np.inf] * len(upper)
    values = [1] * (2 * len(edges)) + [v for _ in np.flatnonzero(vulnerable) for v in (1, -1)]
    if length_target is not None:
        row_indexes.extend([len(upper)] * n)
        col_indexes.extend(range(n))
        values.extend([1] * n)
        lower.append(length_target)
        upper.append(length_target)
    matrix = coo_matrix((values, (row_indexes, col_indexes)), shape=(len(upper), n + 1)).tocsc()
    objective = np.r_[-qualified.astype(int), 1]
    result = milp(objective, integrality=np.ones(n+1), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, lower, upper), options={"mip_rel_gap": 0})
    assert result.success, result.message
    chosen = np.flatnonzero(result.x[:n] > .5).tolist()
    assert round(-result.fun) == int(qualified[chosen].sum()) - bool(vulnerable[chosen].any())
    return chosen


def independent(chosen, n, edges):
    selected = set(chosen)
    assert len(selected) == len(chosen) and all(0 <= i < n for i in selected)
    assert all(a not in selected or b not in selected for a, b in edges)


def proof_type(bundle):
    path = bundle / "live" / "verify.py"
    spec = importlib.util.spec_from_file_location("verified_solver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.IntegerProof


def bitset(v):
    return sum(1 << int(i) for i in np.flatnonzero(v))


def prove(n, edges, certificate, qualified, vulnerable, equal_live, ids, IntegerProof):
    original = certificate["longest_witness"]
    independent(original, n, edges)
    maximum = len(original)
    proof = IntegerProof(n, sorted(edges))
    full = (1 << n) - 1
    yes = bitset(qualified)
    risk = bitset(vulnerable)
    safe = full & ~risk
    nodes = {"length": proof.rule_out([(full, maximum + 1)])}
    for label, length_target in (("coverage_free", None), ("coverage_at_length", maximum)):
        record = certificate[label]
        chosen = record["selected"]
        independent(chosen, n, edges)
        if length_target is not None:
            assert len(chosen) == length_target
        originally = int(qualified[chosen].sum())
        affected = originally - equal_live[:, chosen].sum(axis=1)
        assert np.max(affected) == int(vulnerable[chosen].any())
        worst = int(affected.argmax())
        value = originally - int(affected[worst])
        lower_witness = dict(length=len(chosen), coverage=value, qualified=originally,
                             worst_profile=ids[worst], worst_profile_index=worst,
                             erased=np.flatnonzero(qualified[chosen] & ~equal_live[worst, chosen]).tolist())
        lower_witness["erased"] = [chosen[i] for i in lower_witness["erased"]]
        if "coverage" in record:
            assert all(record[k] == v for k, v in lower_witness.items())
        record.update(lower_witness)

        # Any higher coverage either has no erasable direction, or has at
        # least two more qualified directions. The latter quota can be
        # imposed on the full graph without requiring an erasable direction.
        need_safe = [(safe & yes, value + 1)]
        need_either = [(yes, value + 2)]
        if length_target is not None:
            need_safe.append((safe, length_target))
            need_either.append((full, length_target))
        nodes[label + "_safe"] = proof.rule_out(need_safe)
        nodes[label + "_either"] = proof.rule_out(need_either)
    proof.partition.cache_clear()
    if "proof_nodes" in certificate:
        assert certificate["proof_nodes"] == nodes
    certificate["proof_nodes"] = nodes


def source_case(task):
    args, ref, digests, saved = task
    tag = ref["view"]
    root = args.bundle
    block_path = root / "blocks" / "output" / f"{tag}.json.gz"
    template_path = root / "templates" / f"{tag}.simplex.json.gz"
    across_path = args.graphs / f"{tag}_-1.json"
    block, template, across = map(load, (block_path, template_path, across_path))
    cohort, top = tag.rsplit("_", 1)
    path = args.inputs / f"{cohort}_performance_top{top}.csv"
    assert sha256(path.read_bytes()).hexdigest() == digests[f"inputs/{path.name}"]["sha256"]
    source_hashes = {k: sha256(p.read_bytes()).hexdigest() for k, p in
                     (("raw", path), ("blocks", block_path), ("templates", template_path), ("across", across_path))}
    q, post = forms(archived_inputs(path, block, tag.startswith("genetic")), block)
    graphs = checked_graphs(template, block, across, ref, q, post)
    qualified = q.sum(axis=1) >= 0
    positive = post.sum(axis=2) > 0
    n = len(q)
    fixed_count = len(block["names"])
    IntegerProof = proof_type(root)
    report = {"source_hashes": source_hashes, "rules": {}}
    if saved:
        assert saved["source_hashes"] == source_hashes
    rows = []
    for policy, all_positive in zip(POLICIES, (positive[:fixed_count], positive)):
        live = all_positive & qualified
        vulnerable = qualified & ~all_positive.all(axis=0)
        for mode in MODES:
            original, edges = graphs[mode][policy]
            key = f"{mode}/{policy}"
            if saved:
                certificate = saved["rules"][key]
                assert certificate["longest_witness"] == original
            else:
                certificate = dict(longest_witness=original,
                                   coverage_free={"selected": candidate(n, edges, qualified, vulnerable, None)},
                                   coverage_at_length={"selected": candidate(n, edges, qualified, vulnerable, len(original))})
            prove(n, edges, certificate, qualified, vulnerable, live, block["profiles"], IntegerProof)
            report["rules"][key] = certificate
            rows.append(dict(view=tag, reader_rule=mode, template_policy=policy, cases=block["n"], eligible=n,
                             equal_qualified=int(qualified.sum()), equal_vulnerable=int(vulnerable.sum()),
                             longest=len(original), coverage_free=certificate["coverage_free"]["coverage"],
                             free_witness_length=certificate["coverage_free"]["length"],
                             coverage_at_length=certificate["coverage_at_length"]["coverage"],
                             proof_nodes=sum(certificate["proof_nodes"].values())))
            print(tag, mode, policy, len(original), rows[-1]["coverage_free"], rows[-1]["coverage_at_length"], rows[-1]["proof_nodes"], flush=True)
    return tag, rows, report


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("bundle", "graphs", "inputs", "work"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    digests = load(args.bundle / "sources.json")
    proof_path = args.work / "certificates.json"
    saved = load(proof_path) if args.verify else {}
    with (args.graphs / "all.csv").open(newline="") as stream:
        refs = list(csv.DictReader(stream))
    tasks = [(args, ref, digests, saved.get(ref["view"])) for ref in refs]
    results, certificates = [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for tag, rows, report in pool.map(source_case, tasks):
            results.extend(rows)
            certificates[tag] = report
    assert len(results) == 48 and len(certificates) == 12
    totals = []
    for mode in MODES:
        for policy in POLICIES:
            rows = [row for row in results if row["reader_rule"] == mode and row["template_policy"] == policy]
            total = {key: sum(row[key] for row in rows) for key in
                     ("equal_qualified", "equal_vulnerable", "longest", "coverage_free", "coverage_at_length", "proof_nodes")}
            assert total["longest"] == EXPECTED_LENGTH[mode, policy]
            assert total["equal_qualified"] == 750
            shares = {key + "_fraction": str(Fraction(total[key], total["equal_qualified"]))
                      for key in ("coverage_free", "coverage_at_length")}
            totals.append(dict(reader_rule=mode, template_policy=policy, **total, **shares))
    if not args.verify:
        write_csv(args.work / "views.csv", results)
        write_csv(args.work / "totals.csv", totals)
        proof_path.write_text(json.dumps(certificates, indent=2) + "\n")
    else:
        for name, records in (("views.csv", results), ("totals.csv", totals)):
            with (args.work / name).open(newline="") as stream:
                assert list(csv.DictReader(stream)) == [{k: str(v) for k, v in r.items()} for r in records]
        assert saved == certificates
    for row in totals:
        print(row, flush=True)


if __name__ == "__main__":
    main()
