"""Compare two pinned TabArena IID Space archives using their published ranks."""

import argparse
import itertools
import json
import lzma
import sqlite3
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean


THRESHOLDS = ("0.25", "0.2", "0.15", "0.1", "0.05", "0.025", "0.01", "0.005", "0.001", "0")
DECIMAL_ROUNDING = Fraction(1, 200)
GAP_ROUNDING = 2 * DECIMAL_ROUNDING


def page(db, path):
    ids = db.execute("SELECT chunks FROM page WHERE path = ?", (path,)).fetchone()[0]
    streams = {}
    pieces = []
    for chunk_id in map(int, ids.split()):
        stream, start, length = db.execute(
            "SELECT stream, start, length FROM chunk WHERE id = ?", (chunk_id,)
        ).fetchone()
        if stream not in streams:
            blob = db.execute("SELECT data FROM stream WHERE id = ?", (stream,)).fetchone()[0]
            streams[stream] = lzma.decompress(blob)
        pieces.append(streams[stream][start : start + length])
    return b"".join(pieces).decode("utf-8")


def javascript_data(html, name):
    return json.JSONDecoder(parse_float=Fraction).raw_decode(html.split(f"const {name} = ", 1)[1])[0]


def release(archive, scope):
    location = f"entrants_{scope}/imputation_no/splits_all/tasks_all/datasets_all/"
    with sqlite3.connect(f"{Path(archive).resolve().as_uri()}?mode=ro", uri=True) as db:
        html = page(db, location + "per_dataset_explorer.html")
        config = javascript_data(html, "CONFIG")
        dataset_points = javascript_data(html, "POINTS")
        table = javascript_data(page(db, location + "leaderboard_table.html"), "POINTS")
    counts = {d["key"]: d["splits"] for d in config["datasets"]}
    official = {(row["method"], row["variant"]): row["rank"] for row in table}
    assert len(official) == len(table)
    assert all(row["imputed_pct"] == 0 for row in table)
    dataset_rows = {}
    ranks_by_method = defaultdict(list)
    ranks_by_dataset = defaultdict(list)
    grid_error = Fraction()
    for row in dataset_points:
        dataset = config["datasets"][row["d"]]["key"]
        method = config["methods"][row["m"]]
        key = (method["base"], method["variant"])
        row_key = (dataset, key)
        assert row_key not in dataset_rows
        dataset_rows[row_key] = row
        denominator = 2 * counts[dataset]
        assert Fraction(1, denominator) > 2 * DECIMAL_ROUNDING
        rank = Fraction(round(row["r"] * denominator), denominator)
        grid_error = max(grid_error, abs(row["r"] - rank))
        ranks_by_method[key].append(rank)
        ranks_by_dataset[dataset].append(rank)
    assert grid_error < DECIMAL_ROUNDING
    assert set(official) == set(ranks_by_method)
    for ranks in ranks_by_dataset.values():
        n = len(official)
        assert len(ranks) == n and sum(ranks) == n * (n + 1) // 2
    assert all(len(ranks) == len(counts) for ranks in ranks_by_method.values())
    aggregate = {method: mean(ranks) for method, ranks in ranks_by_method.items()}
    display_error = max(abs(aggregate[method] - printed) for method, printed in official.items())
    assert display_error <= DECIMAL_ROUNDING
    return config["datasets"], dataset_rows, aggregate, official, grid_error, display_error


def describe_pair(pair, initial, final):
    leader, trailer = pair
    return {
        "initial_leader": leader,
        "initial_trailer": trailer,
        "leader_rank_initial": float(initial[leader]),
        "leader_rank_final": float(final[leader]),
        "trailer_rank_initial": float(initial[trailer]),
        "trailer_rank_final": float(final[trailer]),
        "initial_lead": float(initial[trailer] - initial[leader]),
        "final_lead": float(final[trailer] - final[leader]),
        "lead_lost": float(initial[trailer] - initial[leader] - final[trailer] + final[leader]),
    }


def gaps(initial, final, initial_printed, final_printed):
    common = sorted(initial.keys() & final.keys())
    qualified_pairs = []
    for a, b in itertools.combinations(common, 2):
        first_gap = initial[b] - initial[a]
        if first_gap == 0:
            continue
        if first_gap < 0:
            a, b = b, a
        qualified_pairs.append(
            ((a, b), abs(first_gap), final[b] - final[a],
             initial_printed[b] - initial_printed[a], final_printed[b] - final_printed[a])
        )
    thresholds = {}
    for cutoff_string in THRESHOLDS:
        cutoff = Fraction(cutoff_string)
        exact = [(pair, b, a) for pair, b, a, _, _ in qualified_pairs if b >= cutoff]
        strict = [(pair, b, a) for pair, b, a in exact if a < 0]
        weak = [(pair, b, a) for pair, b, a in exact if a <= 0]
        guaranteed = [
            (pair, displayed_final)
            for pair, _, _, displayed_initial, displayed_final in qualified_pairs
            if displayed_initial >= cutoff + GAP_ROUNDING and displayed_initial > GAP_ROUNDING
        ]
        thresholds[cutoff_string] = {
            "qualifying": len(exact),
            "strict_reversal": len(strict),
            "tie_or_reversal": len(weak),
            "max_lost_initial_lead_strict": float(max((b for _, b, _ in strict), default=0)),
            "max_lost_initial_lead_weak": float(max((b for _, b, _ in weak), default=0)),
            "max_lead_erosion": float(max((b - a for _, b, a in exact), default=0)),
            "display_only_guaranteed_qualifying": len(guaranteed),
            "display_only_guaranteed_reversals": sum(a < -GAP_ROUNDING for _, a in guaranteed),
        }
    return {
        "pairs": len(common) * (len(common) - 1) // 2,
        "thresholds": thresholds,
        "strict_reversals": [
            describe_pair(pair, initial, final)
            for pair, _, gap, _, _ in qualified_pairs
            if gap < 0
        ],
        "ties": [
            describe_pair(pair, initial, final)
            for pair, _, gap, _, _ in qualified_pairs
            if gap == 0
        ],
        "most_eroded_lead": describe_pair(
            max(qualified_pairs, key=lambda record: record[1] - record[2])[0], initial, final
        ),
    }


def audit(before, after, scope):
    d1, r1, a1, p1, grid1, err1 = release(before, scope)
    d2, r2, a2, p2, grid2, err2 = release(after, scope)
    assert d1 == d2
    common_rows = r1.keys() & r2.keys()
    same_errors = sum(r1[key]["e"] == r2[key]["e"] and r1[key]["s"] == r2[key]["s"] for key in common_rows)
    assert same_errors == len(common_rows)
    return {
        "scope": scope,
        "methods_before": len(a1),
        "methods_after": len(a2),
        "datasets": len(d1),
        "splits": sum(ds["splits"] for ds in d1),
        "split_counts_per_dataset": sorted({ds["splits"] for ds in d1}),
        "added": [{"method": key, "mean_rank": float(a2[key])} for key in sorted(a2.keys() - a1.keys())],
        "removed": sorted(a1.keys() - a2.keys()),
        "unchanged_displayed_mean_errors_and_sds": same_errors,
        "common_dataset_method_rows": len(common_rows),
        "mean_rank_grid_max_error": float(max(grid1, grid2)),
        "leaderboard_printing_max_error": float(max(err1, err2)),
        "forward_historical_addition": gaps(a1, a2, p1, p2),
        "backwards_as_a_withdrawal": gaps(a2, a1, p2, p1),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--scope", choices=("models", "open"), default="models")
    args = parser.parse_args()
    print(json.dumps(audit(args.before, args.after, args.scope), indent=2))
