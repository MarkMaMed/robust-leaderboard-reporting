import itertools as it
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import rankdata

from check import read_csv, write_csv


def tables():
    for file in sorted(Path("inputs").glob("*_performance_top*.csv")):
        tag = file.stem.replace("_performance_top", "_")
        src = pd.read_csv(file)
        criteria = [c for c in src.columns if c.startswith("Rank_")]
        methods = sorted(src.method.unique())
        cases = []
        for _, case in src.groupby(["DataSet", "op"]):
            assert case.method.is_unique
            if set(case.method) == set(methods):
                cases.append(case.set_index("method").loc[methods, criteria].to_numpy().T)
        yield tag, methods, np.stack(cases)


def rank_sums(scores):
    return rankdata(scores, axis=-1, method="min").sum(axis=0).astype(np.int64)


def domain(g, space):
    if space == "uniform":
        return np.ones((1, g), dtype=np.int64)
    if space == "near":
        return g * np.eye(g, dtype=np.int64) + 3
    assert space == "simplex"
    return np.eye(g, dtype=np.int64)


def individually_possible(f, h):
    okay = ((f >= 0) & (h >= 0)).any(axis=1)
    for i, j in it.combinations(range(f.shape[1]), 2):
        determinant = f[:, j] * h[:, i] - f[:, i] * h[:, j]
        okay |= (h[:, i] > 0) & (h[:, j] < 0) & (determinant >= 0)
        okay |= (h[:, i] < 0) & (h[:, j] > 0) & (determinant <= 0)
    return okay


def maximum(f, h, stored):
    k, g = f.shape
    if k < 2:
        return k
    margins = np.concatenate((f, h)).astype(float)
    margins /= np.maximum(np.abs(margins).max(axis=1), 1)[:, None]
    penalty = np.maximum(0, -margins.min(axis=1))
    coefficients = np.zeros((2 * k + 1, g + k))
    coefficients[:-1, :g] = margins
    coefficients[np.arange(2 * k), g + np.tile(np.arange(k), 2)] = -penalty
    coefficients[-1, :g] = 1
    objective = np.r_[np.zeros(g), -np.ones(k)]
    constraints = LinearConstraint(coefficients, np.r_[-penalty, 1], np.r_[[np.inf] * (2 * k), 1])
    result = milp(objective, integrality=np.r_[np.zeros(g), np.ones(k)], bounds=Bounds(0, 1),
                  constraints=constraints, options={"mip_rel_gap": 0, "time_limit": 10})
    assert result.status == 0, (stored["tag"], stored["space"], stored["drop"], result)
    answer = int(round(-result.fun))
    assert abs(result.fun - result.mip_dual_bound) < 1e-7
    return answer


def check_case(stored, names, full, retained, n):
    keep = [i for i, name in enumerate(names) if name not in stored["drop"].split("|")]
    local_a, local_b = np.where(~np.eye(len(keep), dtype=bool))
    a, b = np.asarray(keep)[local_a], np.asarray(keep)[local_b]
    eligible = full[:, b] - full[:, a]
    lost = retained[:, local_a] - retained[:, local_b]
    g = full.shape[0]
    basis = domain(g, stored["space"])
    f = (4 * eligible.T - n) @ basis.T
    h = lost.T @ basis.T
    one = individually_possible(f, h)
    pairs = [(names[i], names[j]) for i, j in zip(a, b)]
    direct_directions = set(pair for pair, okay in zip(pairs, one) if okay)
    assert direct_directions == set(map(tuple, stored["directions"])), stored
    exact_weight = np.asarray(stored["weights"], dtype=object)
    assert len(exact_weight) == g and min(exact_weight) >= 0 and sum(exact_weight) > 0
    if stored["space"] == "near":
        assert (4 * g * exact_weight >= 3 * sum(exact_weight)).all()
    if stored["space"] == "uniform":
        assert min(exact_weight) == max(exact_weight)
    exact_failure = ((4 * eligible.T - n) @ exact_weight >= 0) & (lost.T @ exact_weight >= 0)
    broken = {pair for pair, flag in zip(pairs, exact_failure) if flag}
    assert broken == set(map(tuple, stored["broken"])) and len(broken) == stored["joint"], stored
    optimum = maximum(f[one], h[one], stored)
    if optimum != len(broken):
        print("OPTIMUM MISMATCH", stored["tag"], stored["space"], stored["drop"], optimum, len(broken), flush=True)
    return dict(tag=stored["tag"], space=stored["space"], d=stored["d"], drop=stored["drop"],
                individual=len(direct_directions), joint=optimum, witness=len(broken),
                directions=sorted(direct_directions))


def get_records(table_rows, names, scores):
    rank_full = rank_sums(scores)
    one_table = []
    for drop, group in it.groupby(sorted(table_rows, key=lambda r: r["drop"]), key=lambda r: r["drop"]):
        members = set(drop.split("|"))
        keep = [i for i, name in enumerate(names) if name not in members]
        rank_retained = rank_sums(scores[:, :, keep])
        for stored in group:
            one_table.append(check_case(stored, names, rank_full, rank_retained, len(scores)))
    return one_table


def shared(tag, names, records, baseline, cap, space):
    values = [r for r in records if r["space"] == space and r["d"] <= cap]
    universe = sorted({pair for r in values for pair in r["directions"]})
    index = {pair: 1 << j for j, pair in enumerate(universe)}
    name_bits = {name: 1 << i for i, name in enumerate(names)}
    def model_mask(listing):
        return sum(name_bits[name] for name in listing.split("|"))
    masks = [(model_mask(r["drop"]), sum(index[p] for p in r["directions"]), r["joint"]) for r in values]
    half = sorted(sum(x) for x in it.combinations(name_bits.values(), len(names) // 2))
    good = []
    joint = []
    for anchors in half:
        largest = 0
        union = 0
        for removed, directions, optimum in masks:
            if anchors & removed == 0:
                union |= directions
                largest = max(largest, optimum)
        good.append(int(baseline["eligible"]) - union.bit_count())
        joint.append(largest)
    best_good = max(good)
    best_joint = min(joint)
    select = good.index(best_good)
    assert best_good == int(baseline["exact"])
    assert half[select] == model_mask(baseline["exact_anchors"])
    conditionally_optimal = [j for j, g in zip(joint, good) if g == best_good]
    return dict(tag=tag, space=space, d=cap, any=len(universe), shared_roster=max(r["individual"] for r in values),
                shared_both=max(r["joint"] for r in values), joint_opt=best_joint,
                top=joint[half.index(model_mask(baseline["top_anchors"]))],
                greedy=joint[half.index(model_mask(baseline["greedy_anchors"]))], selected=joint[select],
                best_tie=min(conditionally_optimal), worst_tie=max(conditionally_optimal),
                loss=best_good - max(g for j, g in zip(joint, good) if j == best_joint),
                mean=sum(joint) / len(joint), num_joint_opt=joint.count(best_joint))


def main():
    source = json.loads(Path("results/joint.json").read_text())
    correction = json.loads(Path("results/correction.json").read_text())
    original_shared = {(r["tag"], r["space"], int(r["d"])): r for r in read_csv("results/shared.csv")}
    bounded = {(r["tag"], r["space"], int(r["cap"])): r
               for r in read_csv("verify/views.csv") if r["cap"] in ("1", "2")}
    checked = []
    corrected = []
    shared_rows = []
    for tag, names, scores in tables():
        if tag.startswith("genetic"):
            corrected.extend(get_records([r for r in correction if r["tag"] == tag], names, scores))
            keep = [name != "CPA" for name in names]
            names = [name for name in names if name != "CPA"]
            scores = scores[:, :, keep]
        rows = [r for r in source if r["tag"] == tag]
        local = get_records(rows, names, scores)
        checked.extend(local)
        for space, cap in it.product(("near", "simplex"), (1, 2)):
            key = (tag, space, cap)
            report = shared(tag, names, local, bounded[key], cap, space)
            original = original_shared[key]
            for field, value in report.items():
                if field == "mean":
                    assert abs(value - float(original[field])) < 1e-10, (key, field, value, original[field])
                elif str(value) != original[field]:
                    print("SHARED MISMATCH", key, field, value, original[field], flush=True)
            shared_rows.append(report)
        print(f"{tag}: checked {len(local)} joint scenarios and four shared rows", flush=True)
    assert len(checked) == len(source)
    assert len(corrected) == len(correction)
    assert len(shared_rows) == len(original_shared)
    write_csv("joint_independent.csv", checked)
    write_csv("correction_independent.csv", corrected)
    write_csv("shared_independent.csv", shared_rows)
    assert all(r["joint"] == r["witness"] for r in checked + corrected)
    print(f"Joint: {len(checked)} checked, {sum(r['individual'] > 1 for r in checked)} solved by MILP.")
    print(f"Correction: {len(corrected)} checked, {sum(r['individual'] > 1 for r in corrected)} solved by MILP.")
    print(f"Shared: {len(shared_rows)} checked.")


if __name__ == "__main__":
    main()

