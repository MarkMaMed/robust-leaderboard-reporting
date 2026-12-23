from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from recompute import table

appendix = {"cellular_iid_100":[217,14,152,131,34,8,12,54,75,85],"cellular_iid_5000":[217,14,150,122,59,14,14,55,71,75],"cellular_ood_100":[215,14,171,165,33,6,12,58,88,89],"cellular_ood_5000":[217,14,150,123,52,13,13,72,75,79],"chemical_combo_100":[59,6,26,18,9,5,5,18,21,21],"chemical_combo_5000":[59,6,22,7,5,4,4,16,21,21],"chemical_single_100":[1008,9,64,55,27,7,8,23,33,33],"chemical_single_5000":[1008,9,58,42,21,9,9,34,37,37],"genetic_combo_100":[654,14,166,148,45,5,12,64,107,107],"genetic_combo_5000":[654,14,142,102,31,10,13,85,87,91],"genetic_single_100":[2181,14,149,118,21,3,12,84,98,111],"genetic_single_5000":[2181,14,130,78,22,6,12,92,96,105]}
results = Path("results")
audit = {row["tag"]: row for row in table("audit")}
coverage = {row["tag"]: row for row in table("coverage") if row["space"] == "simplex" and int(row["k"]) == int(row["m"]) // 2}
assert len(appendix) == 12
for tag, row in appendix.items():
    expected = [audit[tag][field] for field in ("n", "m", "pairs", "fail", "one", "forced", "opt")]
    expected += [coverage[tag][field] for field in ("top", "greedy", "optimal")]
    assert row == list(map(int, expected)), (tag, row, expected)
print("All 120 numeric appendix cells match.", flush=True)

orders = {}
archive_rows = 0
archive_error = 0
dropped_case_sizes = []
cpa_rows = 0
reversals = []
for filename in sorted(Path("inputs").glob("*_performance_top*.csv")):
    tag = filename.stem.replace("_performance_top", "_")
    dataset = pd.read_csv(filename)
    methods = sorted(dataset["method"].unique())
    cols = [name for name in dataset.columns if name.startswith("Rank_")]
    archive_rows += len(dataset)
    archive_error = max(archive_error, abs(dataset[cols].to_numpy().mean(axis=1) - dataset["ac_rank"].to_numpy()).max())
    grouped = dataset.groupby(["DataSet", "op"])
    assert np.array_equal(grouped[cols].rank(method="min"), dataset[cols])
    complete = []
    original = []
    for case, group in grouped:
        if len(group) != len(methods):
            dropped_case_sizes.append(len(group))
            continue
        ranks = group.sort_values("method")[cols].to_numpy().T
        if tag.startswith("genetic"):
            cpa_rows += 1
            ranks = np.delete(ranks, methods.index("CPA"), axis=1)
        complete.append(ranks)
    R = np.asarray(complete)
    names = [name for name in methods if name != "CPA" or not tag.startswith("genetic")]
    new_rank = 1 + (R[:, :, :, None] > R[:, :, None, :]).sum(3)
    recomputed = (R[:, :, :, None] > R[:, :, None, :]).sum(0)
    np.testing.assert_array_equal(recomputed, np.load(results / (tag + ".npz"))["C"])
    orders[tag] = R, names, new_rank
    if tag.startswith("genetic"):
        old_means = R.mean(axis=(0, 1))
        new_means = new_rank.mean(axis=(0, 1))
        for i, j in combinations(range(len(names)), 2):
            old = old_means[j] - old_means[i]
            new = new_means[j] - new_means[i]
            if old * new < 0:
                reversals.append((tag, names[i], names[j], old, new))

assert (archive_rows, dropped_case_sizes, cpa_rows) == (116052, [13, 13], 5670)
assert archive_error < 3.4e-14
assert len(reversals) == 3 and round(max(abs(row[3]) for row in reversals), 3) == 0.109
print("Raw rank reconstruction:", archive_rows, archive_error, dropped_case_sizes, cpa_rows, len(reversals), flush=True)
mixed = json.loads((results / "mixed.json").read_text())
assert len(mixed) == 911 == len({(r["tag"], r["a"], r["b"]) for r in mixed})
for witness in mixed:
    R, names, full = orders[witness["tag"]]
    a, b = (names.index(witness[endpoint]) for endpoint in ("a", "b"))
    weights = np.array(witness["weights"])
    assert np.count_nonzero(weights) == 2
    full_gap = weights @ (full[:, :, b] - full[:, :, a]).sum(0)
    subs = [names.index(name) for name in witness["keep"]]
    Sa, Sb = subs.index(a), subs.index(b)
    S = R[:, :, subs]
    survivor = (S[:, :, :, None] > S[:, :, None, :]).sum(3)
    survivor_gap = weights @ (survivor[:, :, Sb] - survivor[:, :, Sa]).sum(0)
    den = len(R) * weights.sum()
    assert 4 * full_gap == den == witness["den"]
    assert full_gap == witness["orig"] and survivor_gap == witness["gap"] < 0
print("All 911 mixture-only witnesses reproduce exactly from the raw orders.", flush=True)

all_paths = table("paths")
primary_simplex = {tag: [row for row in all_paths if row["tag"] == tag and row["space"] == "simplex"] for tag in appendix}
for tolerance, expected in ((0,54), (1,34), (9,0)):
    observed = sum(int(rows[min(tolerance, len(rows) - 1)]["released"]) for rows in primary_simplex.values())
    assert observed == expected, (tolerance, observed, expected)
    print("Paths", tolerance, observed, flush=True)

