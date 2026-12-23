#!/usr/bin/env python3
"""Verify selected fixed-weight scenarios by reranking the original input rows."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--fixed", type=Path, required=True)
    args = parser.parse_args()
    with args.fixed.open(newline="") as file:
        fixed = list(csv.DictReader(file))
    policies = json.loads((args.results / "one_correction.json").read_text())
    checked = 0
    for path in sorted(args.inputs.glob("*_performance_top*.csv")):
        tag = path.stem.replace("_performance_top", "_")
        raw = pd.read_csv(path)
        key = ["DataSet", "op"]
        counts = raw.groupby(key)["method"].transform("size")
        raw = raw[counts == raw["method"].nunique()].sort_values([*key, "method"])
        if tag.startswith("genetic"):
            raw = raw[raw["method"] != "CPA"]
        names = sorted(raw["method"].unique())
        size = len(names)
        assert (raw["method"].to_numpy().reshape(-1, size) == names).all()
        columns = list(raw.filter(regex="^Rank_").columns)
        ranks = raw[columns].to_numpy().reshape(-1, size, len(columns))
        cases = len(ranks)
        full = rankdata(ranks, method="min", axis=1).sum(axis=0).astype(np.int64)
        rows = [row for row in fixed if row["tag"] == tag]
        departures = [()] + list(combinations(names, 1)) + list(combinations(names, 2))
        reranked = {}
        for drop in departures:
            retain = [name not in drop for name in names]
            live = rankdata(ranks[:, retain, :], method="min", axis=1).sum(axis=0).astype(np.int64)
            reranked[drop] = dict(zip([name for name, keep in zip(names, retain) if keep], live))
        for row in rows:
            weights = np.array(list(map(int, row["weight_vector"].split("|"))))
            assert row["criteria"].split("|") == columns
            drop = tuple(row["drop"].split("|")) if row["drop"] else ()
            obj = next(p for p in policies if (p["tag"], p["space"]) == (tag, row["space"]))
            blocked = {"all_eligible": set(), "zero_loss": obj["directions"], "common_weight": obj["exclude"],
                       "different_readers": obj["exclude_all_readers"]}[row["policy"]]
            blocked = set(map(tuple, blocked))
            original = dict(zip(names, full @ weights))
            qualified = [(a, b) for a in names for b in names if 4 * (original[b] - original[a]) >= cases * weights.sum()]
            active = [(a, b) for a, b in qualified if (a, b) not in blocked]
            possible = []
            for other_drop, live_ranks in reranked.items():
                gaps = [(live_ranks[b] - live_ranks[a]) @ weights
                        for a, b in active if a in live_ranks and b in live_ranks]
                missing = len(active) - len(gaps)
                ties = sum(gap == 0 for gap in gaps)
                reversed_ = sum(gap < 0 for gap in gaps)
                possible.append((other_drop, missing, ties, reversed_))
            scores = {"no_withdrawal": lambda v: 0, "most_absent": lambda v: v[1],
                      "fewest_valid": lambda v: sum(v[1:]), "most_sign_losses": lambda v: sum(v[2:])}
            selected = max(possible, key=scores[row["selector"]])
            assert selected[0] == drop
            assert list(selected[1:]) == [int(row[key]) for key in ("absent", "ties", "reversals")]
            assert len(qualified) == int(row["weight_qualified"])
            assert len(active) == int(row["active"])
            assert len(active) - sum(selected[1:]) == int(row["valid"])
            checked += 1
    assert checked == len(fixed)
    print(f"Verified {checked:,} fixed-weight rows by reranking all allowed releases from the source weak orders.")


if __name__ == "__main__":
    main()

