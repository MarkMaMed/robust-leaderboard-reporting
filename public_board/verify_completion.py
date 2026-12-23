#!/usr/bin/env python3
"""Verify public comparison-rank witnesses without their generator or a solver."""

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path


METRICS = (
    "DES",
    "PDS",
    "MAE",
    "spearman_deg",
    "spearman_lfc",
    "AUPRC",
    "pearson_delta",
)
ENTRANT = "Lingshu-Cell"
WINNER = "cleopatra"
VISIBLE = 26
MOVED_OMITTED_ROW = VISIBLE
ALIASES = {"BM_xTVCBM": "BM_xTVC", "Xcompass": "XCompas"}


def check(condition, description):
    if not condition:
        raise ValueError(description)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def competition_ranks(rows):
    """Give each score 1 plus the count of strictly better scores."""
    return [
        tuple(1 + sum(other < value for other in column) for value in column)
        for column in zip(*rows)
    ]


def rank_matrix(rows):
    return list(zip(*competition_ranks(rows)))


def comparison(left, right):
    return (left > right) - (left < right)


def changed_comparisons(first, second):
    return {
        (i, j, criterion)
        for i, j in combinations(range(len(first)), 2)
        for criterion in range(len(METRICS))
        if comparison(first[i][criterion], first[j][criterion])
        != comparison(second[i][criterion], second[j][criterion])
    }


def score_matrix(records, missing_deg=None):
    matrix = []
    for record in records:
        row = []
        for metric in METRICS:
            if record[metric]:
                score = Decimal(record[metric])
                check(score.is_finite(), f"Nonfinite score for {record['team']} on {metric}")
            else:
                check(metric == "spearman_deg" and missing_deg is not None, "Unexpected missing score")
                score = missing_deg
            row.append(score if metric == "MAE" else -score)
        matrix.append(tuple(row))
    return matrix


def read_public_inputs(board):
    official = sorted(
        read_rows(board / "arc_vcc_2025_generalist_published_25.csv"),
        key=lambda row: int(row["official_placement"]),
    )
    reported = read_rows(board / "lingshu_cell_arxiv_v1_table_b1_26.csv")
    names = [row["team"] for row in official]
    check([int(row["official_placement"]) for row in official] == list(range(1, VISIBLE)),
          "Nonconsecutive official placements")
    check(len(set(names)) == VISIBLE - 1 and names[0] == WINNER, "Unexpected official roster")
    by_name = {ALIASES.get(row["team"], row["team"]): row for row in reported}
    order = [ENTRANT, *names]
    check(len(reported) == len(by_name) == len(order) and set(by_name) == set(order),
          "The reported roster differs from the official roster plus entrant")
    table = [by_name[name] for name in order]
    table_scores = score_matrix(table)
    table_ranks = rank_matrix(table_scores)
    missing_rows = []
    rounded_cells = 0
    for i, reported_row in enumerate(table):
        recorded = tuple(int(reported_row[f"{metric}_rank"]) for metric in METRICS)
        check(table_ranks[i] == recorded, f"Criterion ranks disagree with Table B1 for {order[i]}")
        computed_mean = Fraction(sum(recorded), len(METRICS))
        check(round(computed_mean, 1) == Fraction(reported_row["reported_average_rank"]),
              f"Average rank disagrees with Table B1 for {order[i]}")
        if i == 0:
            continue
        for metric in METRICS:
            displayed = Decimal(reported_row[metric])
            original = official[i - 1][metric]
            if original:
                check(Decimal(original).quantize(displayed, rounding=ROUND_HALF_UP) == displayed,
                      f"Scores disagree after rounding for {order[i]} on {metric}")
                rounded_cells += 1
            else:
                check(metric == "spearman_deg" and displayed == 0, "Unexpected null/zero pair")
                missing_rows.append(i)
    check(rounded_cells == 169 and len(missing_rows) == 6, "Unexpected source cell counts")
    print(f"Sources: {rounded_cells} official non-null cells match at printed precision; "
          f"6 official null Spearman #DEG cells are printed as zeros.")
    print(f"Table B1: reconstructed {len(table) * len(METRICS)} criterion ranks and all means.")
    scores = {
        "table": table_scores,
        "zero": [table_scores[0], *score_matrix(official, Decimal(0))],
        "last": [table_scores[0], *score_matrix(official, Decimal(-1))],
    }
    return names, scores, missing_rows


def validate_world(world, expected_scores, mode, label):
    prefix = f"{mode}/{label}"
    check(isinstance(world, list) and len(world) == 51, f"{prefix}: world size")
    check(all(isinstance(row, list) and len(row) == len(METRICS) for row in world),
          f"{prefix}: criterion count")
    check(all(type(value) is int and 1 <= value <= 51 for row in world for value in row),
          f"{prefix}: score entries are integer ranks within the roster")
    check(rank_matrix(world) == list(map(tuple, world)), f"{prefix}: noncanonical full ranks")
    visible_ranks = rank_matrix(world[:VISIBLE])
    check(visible_ranks == rank_matrix(expected_scores), f"{prefix}: visible score order changed")
    visible_sums = list(map(sum, visible_ranks))
    check(visible_sums[0] < min(visible_sums[1:]), f"{prefix}: visible entrant lead")
    pre_ranks = rank_matrix(world[1:])
    pre_sums = list(map(sum, pre_ranks))
    official_sums = pre_sums[: VISIBLE - 1]
    first_omitted = min(pre_sums[VISIBLE - 1 :])
    check(all(a < b for a, b in zip(official_sums, official_sums[1:])),
          f"{prefix}: official pre-insertion order changed")
    check(first_omitted > official_sums[-1], f"{prefix}: omitted row reaches published top 25")
    return pre_ranks, pre_sums, visible_sums, list(map(sum, world))


def verify_pair(board, mode, names, scores, missing_rows):
    witness = json.loads((board / f"completion_{mode}.json").read_text(encoding="utf-8"))
    check(witness["mode"] == mode and witness["names"] == names, f"{mode}: witness metadata")
    x, y = witness["x"], witness["y"]
    x_pre, pre_sums, visible, x_final = validate_world(x, scores, mode, "x")
    y_pre, _, _, y_final = validate_world(y, scores, mode, "y")
    check(x_pre == y_pre, f"{mode}: pre-insertion weak order differs")
    changes = changed_comparisons(x, y)
    metrics = sorted(metric for _, _, metric in changes)
    check(len(changes) == 4 and metrics == sorted(witness["flex"]), f"{mode}: changed metrics")
    check(changes == {(0, MOVED_OMITTED_ROW, metric) for metric in metrics},
          f"{mode}: changed pair differs from entrant and distinguished omitted row")
    check(all(x[0][metric] < x[MOVED_OMITTED_ROW][metric]
              and y[0][metric] > y[MOVED_OMITTED_ROW][metric] for metric in metrics),
          f"{mode}: a changed relation was not a strict reversal")
    quanta = Fraction(1, 4)
    x_lead = Fraction(x_final[1] - x_final[0], len(METRICS))
    y_lead = Fraction(y_final[0] - y_final[1], len(METRICS))
    check(x_lead >= quanta and y_lead >= quanta, f"{mode}: target quarter-rank lead fails")
    check(x_final[0] < min(x_final[1:]), f"{mode}: entrant is not strictly first in x")
    check(y_final[1] < min(y_final[:1] + y_final[2:]), f"{mode}: winner is not strictly first in y")
    last_public = pre_sums[VISIBLE - 2]
    first_omitted = min(pre_sums[VISIBLE - 1 :])
    changed = ", ".join(METRICS[metric] for metric in metrics)
    print(f"{mode}: pre-insertion last published sum {last_public}, best omitted sum {first_omitted}; "
          f"visible entrant/winner sums {visible[0]}/{visible[1]}; "
          f"full x {x_final[0]}/{x_final[1]}, full y {y_final[0]}/{y_final[1]}; "
          f"opposite leads {x_lead}, {y_lead}.")
    print(f"{mode}: changed comparisons in {changed}.")
    if mode == "last":
        spearman = METRICS.index("spearman_deg")
        null_rank = x[missing_rows[0]][spearman]
        behind = sum(row[spearman] > null_rank for row in x[VISIBLE:])
        print(f"{mode}: {behind} omitted rows trail the tied nulls on Spearman #DEG in x.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", nargs="?", type=Path,
                        default=Path(__file__).resolve().parent,
                        help="directory containing both input CSVs and completion JSONs")
    args = parser.parse_args()
    names, scores, missing_rows = read_public_inputs(args.board)
    for mode in ("table", "zero", "last"):
        verify_pair(args.board, mode, names, scores[mode], missing_rows)
    print("PASS: all three rank-only witness pairs.")


if __name__ == "__main__":
    main()

