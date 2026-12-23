"""Exact certificates for the fixed-template across-reader budget of three."""

from argparse import ArgumentParser
from collections import Counter
from csv import DictReader, reader as csv_reader
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np

CAP = 3
GAP = ("chemical_single_5000", 20)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def initialize(bundle):
    global B, reader, pins
    B = bundle
    sys.path.insert(0, str(bundle))
    from readers import verify as reader
    pins = read(bundle / "reader_coverage/sources.json")


def rank_sums(raw):
    return (raw[..., :, None] > raw[..., None, :]).sum(axis=(0, 3), dtype=np.int64)


def inputs_for(inputs, tag):
    family, size = tag.rsplit("_", 1)
    file = f"{family}_performance_top{size}.csv"
    assert sha256((inputs / file).read_bytes()).hexdigest() == pins["inputs/" + file]["sha256"]
    raw, roster = reader.read_ranks(inputs, tag)
    with (inputs / file).open(encoding="utf-8", newline="") as source:
        criteria = [s for s in next(csv_reader(source)) if s.startswith("Rank_")]
    metadata = read(B / "results" / f"{tag}.json")
    assert roster == metadata["names"] and criteria == metadata["criteria"]
    n, g, m = raw.shape
    assert n == metadata["summary"]["n"]
    original = rank_sums(raw)
    pairs, corners = [], []
    for a, b in permutations(range(m), 2):
        gap = (original[:, b] - original[:, a]).tolist()
        old_domain = reader.qualification(gap, n, "simplex")
        if old_domain:
            pairs.append([a, b])
            corners.append(np.asarray(old_domain, dtype=np.int64))
    a, b = np.asarray(pairs).T
    release = []
    for drop in range(-1, m):
        remaining = [k for k in range(m) if k != drop]
        current = raw[:, :, remaining]
        scores = rank_sums(current)
        mapped = {method: i for i, method in enumerate(remaining)}
        present = (a != drop) & (b != drop)
        u = [mapped[i] for i in a[present]]
        v = [mapped[i] for i in b[present]]
        for template in (-1, *remaining):
            # One copied entrant has the same raw threshold as the template.
            # Ties are handled by the strict predecessor indicator.
            after = scores
            if template >= 0:
                after = scores + (current > raw[:, :, [template]]).sum(axis=0, dtype=np.int64)
            lead = np.zeros((len(pairs), g), dtype=np.int64)
            lead[present] = (after[:, v] - after[:, u]).T
            release.append((present, lead))
    present = np.stack([entry[0] for entry in release])
    new = np.stack([entry[1] for entry in release])
    return n, pairs, corners, present, new


def losses_and_constraints(n, corners, present, gaps, denominator):
    assert denominator in (1, 20)
    loss = denominator * gaps + (n if denominator == 20 else 0)
    max_weight = max(int(np.abs(w).max()) for w in corners)
    assert int(np.abs(loss).max()) * max_weight * loss.shape[2] < 2**63
    possible = np.stack([(loss[:, i] @ w.T <= 0).any(axis=1) for i, w in enumerate(corners)], axis=1)
    possible &= present
    rows = np.unique(possible[possible.sum(axis=1) > CAP], axis=0)
    return possible, rows.astype(np.int64)


def restricted(matrix, fixed):
    columns = [i for i in range(matrix.shape[1]) if i not in fixed]
    taken = [i for i, value in fixed.items() if value]
    rhs = tuple(CAP - int(v) for v in matrix[:, taken].sum(axis=1))
    free = matrix[:, columns]
    return columns, taken, rhs, free


def bound(matrix, dual, unit, fixed):
    assert type(unit) is int and unit > 0
    assert type(dual) is list and len(dual) == len(matrix)
    assert all(type(v) is int and v >= 0 for v in dual)
    _, ones, rhs, free = restricted(matrix, fixed)
    # If any row already exceeds the budget, the fixed assignment is infeasible.
    if any(rhs_i < 0 for rhs_i in rhs):
        return -1
    weighted = [0] * free.shape[1]
    value = unit * len(ones)
    for coefficient, room, row in zip(dual, rhs, free):
        if coefficient:
            value += coefficient * room
            for i in np.flatnonzero(row):
                weighted[i] += coefficient
    return (value + sum(max(0, unit - v) for v in weighted)) // unit


def verify_tree(matrix, tree, unit, fixed, target):
    if set(tree) == {"dual"}:
        upper = bound(matrix, tree["dual"], unit, fixed)
        assert upper <= target, (fixed, upper, target)
        return upper, 1
    assert set(tree) == {"column", "zero", "one"}
    j = tree["column"]
    assert type(j) is int and 0 <= j < matrix.shape[1] and j not in fixed
    m0, leaves0 = verify_tree(matrix, tree["zero"], unit, {**fixed, j: 0}, target)
    m1, leaves1 = verify_tree(matrix, tree["one"], unit, {**fixed, j: 1}, target)
    return max(m0, m1), leaves0 + leaves1


def gen_proof(matrix, target, unit):
    """The floating proposal is separate from the exact bound verification."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix

    def relaxation(fixed):
        columns, _, rhs, free = restricted(matrix, fixed)
        if any(v < 0 for v in rhs):
            return {"dual": [0] * len(matrix)}, []
        lp = linprog(-np.ones(len(columns)), A_ub=csr_matrix(free), b_ub=rhs,
                     bounds=(0, 1), method="highs")
        assert lp.success
        dual = [max(0, round(-float(y) * unit)) for y in lp.ineqlin.marginals]
        if bound(matrix, dual, unit, fixed) <= target:
            return {"dual": dual}, []
        frac = sorted((abs(x - .5), j) for j, x in zip(columns, lp.x) if 1e-8 < x < 1 - 1e-8)
        assert frac, (fixed, lp.fun)
        return None, [j for _, j in frac]

    def search(fixed):
        proof, choices = relaxation(fixed)
        if proof is not None:
            return proof
        # Prefer a single split with two verifiable LP leaves.
        for j in choices:
            pieces = tuple(relaxation({**fixed, j: v})[0] for v in (0, 1))
            if all(p is not None for p in pieces):
                return dict(column=j, zero=pieces[0], one=pieces[1])
        j = choices[0]
        return dict(column=j, zero=search({**fixed, j: 0}), one=search({**fixed, j: 1}))

    return search({})


def check_one(certificates, supplemental, tag, denominator, source):
    n, pairs, corners, present, gaps = source
    doc = read(certificates / f"{tag}-{denominator}.json")
    assert doc["pairs"] == pairs
    possible, matrix = losses_and_constraints(n, corners, present, gaps, denominator)
    selected = doc["across"]
    assert len(set(selected)) == len(selected) and all(type(i) is int and 0 <= i < len(pairs) for i in selected)
    assert (possible[:, selected].sum(axis=1) <= CAP).all(), (tag, denominator)
    original_upper = bound(matrix, doc["dual"], doc["unit"], {})
    lower = len(selected)
    assert original_upper >= lower
    if (tag, denominator) == GAP:
        target = read(supplemental)
        assert target["view"] == tag and target["denominator"] == denominator
        upper, leaves = verify_tree(matrix, target["tree"], target["unit"], {}, lower)
    else:
        upper, leaves = original_upper, 0
    assert upper == lower
    return dict(view=tag, denominator=denominator, length=lower, initial_upper=original_upper, upper=upper,
                profiles=len(possible), constraints=len(matrix), split_leaves=leaves)


def main():
    parser = ArgumentParser(description=__doc__)
    for opt in ("bundle", "inputs", "certificates", "supplemental"):
        parser.add_argument("--" + opt, type=lambda x: Path(x).resolve(), required=True)
    parser.add_argument("--generate-gap", action="store_true")
    parser.add_argument("--tags", nargs="+")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python assertions.")
    initialize(args.bundle)
    if args.generate_gap:
        tag, denominator = GAP
        n, pairs, corners, present, gaps = inputs_for(args.inputs, tag)
        doc = read(args.certificates / f"{tag}-{denominator}.json")
        assert pairs == doc["pairs"]
        _, matrix = losses_and_constraints(n, corners, present, gaps, denominator)
        unit = doc["unit"]
        tree = gen_proof(matrix, len(doc["across"]), unit)
        print("Gap proof", verify_tree(matrix, tree, unit, {}, len(doc["across"])), flush=True)
        args.supplemental.write_text(json.dumps(dict(view=tag, denominator=denominator, unit=unit, tree=tree),
                                               separators=(",", ":")) + "\n", encoding="utf-8")
    with (args.certificates / "fixed_audit.csv").open(encoding="utf-8", newline="") as source:
        table = {(row["view"], int(row["den"])): row for row in DictReader(source)}
    summary = Counter()
    audited_upper = Counter()
    for tag in args.tags or reader.VIEWS:
        source = inputs_for(args.inputs, tag)
        for denominator in (1, 20):
            checked = check_one(args.certificates, args.supplemental, tag, denominator, source)
            old = table[tag, denominator]
            assert int(old["three_across_lower"]) == checked["length"]
            archival_upper = int(old["three_across_upper"])
            assert archival_upper in (checked["initial_upper"], checked["upper"])
            audited_upper[denominator] += archival_upper
            summary[denominator] += checked["length"]
            print(json.dumps(checked), flush=True)
    if not args.tags:
        for denominator in (1, 20):
            old = table["total", denominator]
            assert int(old["three_across_lower"]) == summary[denominator]
            assert int(old["three_across_upper"]) == audited_upper[denominator]
    print("Verified across-reader optimum sums", dict(summary))


if __name__ == "__main__":
    main()

