#!/usr/bin/env python3
"""Verify rank witnesses that also fix the public Final leaderboard projection."""

import argparse
from decimal import Decimal
from html.parser import HTMLParser
import json
from pathlib import Path

from verify_completion import (
    METRICS,
    VISIBLE,
    changed_comparisons,
    check,
    rank_matrix,
    read_public_inputs,
    read_rows,
    validate_world,
)


class LeaderboardPayload(HTMLParser):
    """Collect leaderboard objects from the serialized page data."""

    def __init__(self):
        super().__init__()
        self.records = {}
        self.in_script = False
        self.decoder = json.JSONDecoder(parse_float=Decimal)

    def handle_starttag(self, tag, attrs):
        self.in_script = tag == "script"

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_script = False

    def handle_data(self, data):
        prefix = "self.__next_f.push("
        if not self.in_script or not data.startswith(prefix):
            return
        args, _ = self.decoder.raw_decode(data[len(prefix):])
        if len(args) < 2 or not isinstance(args[1], str):
            return
        for key in ("finalEntries", "generalistEntries"):
            marker = f'"{key}":'
            if marker in args[1]:
                records, _ = self.decoder.raw_decode(args[1].split(marker, 1)[1])
                check(key not in self.records or self.records[key] == records,
                      f"Conflicting archived values for {key}")
                self.records[key] = records


def archive_check(board, archived_page, final):
    parser = LeaderboardPayload()
    parser.feed(archived_page.read_text(encoding="utf-8"))
    official = parser.records["generalistEntries"]
    finals = parser.records["finalEntries"]
    check(sorted(row["rank"] for row in official) == list(range(1, VISIBLE)),
          "Unexpected archived Generalist size or ranks")
    check(sorted(row["rank"] for row in finals) == list(range(1, 101)),
          "Unexpected archived Final size or ranks")
    by_team = {item["teamId"]: item for item in official}
    top_fifty = {item["rank"]: item for item in finals if item["rank"] <= 50}
    check(len(by_team) == 25 and len({item["teamId"] for item in top_fifty.values()}) == 50,
          "Ambiguous archived teamId match")
    official_columns = (
        "deScore", "pertScore", "maeScore", "deSpearmanSig", "deSpearmanLfcSig",
        "prAuc", "pearsonDelta",
    )
    official_csv = {row["team"]: row for row in read_rows(
        board / "arc_vcc_2025_generalist_published_25.csv")}
    for row in official:
        csv_row = official_csv[row["teamName"]]
        check(int(csv_row["official_placement"]) == row["rank"], "Archived Generalist rank mismatch")
        for metric, key in zip(METRICS, official_columns):
            score = Decimal(csv_row[metric]) if csv_row[metric] else None
            check(score == row[key], f"Archived Generalist {metric} value mismatch")
    differences = []
    for row in final:
        source = top_fifty[int(row["final_position"])]
        shown = by_team.get(source["teamId"])
        check((shown["rank"] if shown else 0) == int(row["shown"]),
              "Archived teamId mapping disagrees with final50.csv")
        for metric, key in zip(METRICS[:3], official_columns[:3]):
            check(Decimal(row[metric]) == source[key], f"Archived Final {metric} value mismatch")
        if shown:
            check(shown["teamName"] == source["teamName"], "Archived team names disagree")
            differences.append(tuple(abs(shown[key] - source[key]) for key in official_columns[:3]))
    maxima = ", ".join(f"{metric} {max(values):.6g}"
                       for metric, values in zip(METRICS, zip(*differences)))
    print(f"Archive: verified all 175 Generalist and 150 Final cells, "
          f"plus the teamId mapping. Max score differences are {maxima}.")


def final_scores(row):
    des, pds, mae = (Decimal(row[metric]) for metric in METRICS[:3])
    return -des, -pds, mae


def verify_proxy(board, final, version, mode, visible, missing_rows):
    witness = json.loads((board / f"proxy_{version}_{mode}.json").read_text(encoding="utf-8"))
    check((witness["version"], witness["mode"]) == (version, mode), "Proxy metadata")
    omitted = [row for row in final if row["shown"] == "0"]
    expected = list(visible)
    if version == "final":
        for item in final:
            shown = int(item["shown"])
            if shown:
                expected[shown] = (*final_scores(item), *visible[shown][3:])
    known_three = rank_matrix([*(row[:3] for row in expected),
                               *(final_scores(row) for row in omitted)])
    label = f"{version}/{mode}"
    x, y = witness["x"], witness["y"]
    x_pre, pre, visible_sums, x_post = validate_world(x, expected, label, "x")
    y_pre, _, _, y_post = validate_world(y, expected, label, "y")
    check(x_pre == y_pre, f"{label}: pre-insertion orders differ")
    for world in (x, y):
        check([tuple(row[:3]) for row in world] == known_three,
              f"{label}: the full first-three-metric projection disagrees with the scores")
        check(world[0][:3] == [49, 17, 1], f"{label}: candidate projection changed")
    changes = changed_comparisons(x, y)
    flipped = {j for i, j, metric in changes}
    check(len(changes) == 4 and len(flipped) == 2, f"{label}: wrong number of changes or rows")
    check({i for i, j, metric in changes} == {0}
          and min(flipped) >= VISIBLE
          and {metric for i, j, metric in changes} == set(range(3, 7)),
          f"{label}: changed pairs are outside the entrant/omitted free-metric comparisons")
    check(all(x[i][metric] < x[j][metric] and y[i][metric] > y[j][metric]
              for i, j, metric in changes), f"{label}: a changed comparison was not reversed")
    check(tuple(sorted(flipped).index(j) for i, j, metric in sorted(changes, key=lambda c: c[2]))
          == tuple(witness["groups"]), f"{label}: changed groups disagree with metadata")
    check(x_post[1] - x_post[0] >= 2 and y_post[0] - y_post[1] >= 2, f"{label}: insufficient leads")
    check(x_post[0] < min(x_post[1:]), f"{label}: entrant is not strictly first in x")
    check(y_post[1] < min(y_post[:1] + y_post[2:]), f"{label}: official winner is not strictly first in y")
    positions = [int(omitted[j - VISIBLE]["final_position"]) for j in sorted(flipped)]
    print(f"{label}: original last published / best omitted sums {pre[24]}/{min(pre[25:])}; "
          f"visible entrant/winner {visible_sums[0]}/{visible_sums[1]}; "
          f"full x {x_post[0]}/{x_post[1]}, full y {y_post[0]}/{y_post[1]}; "
          f"changed Final rows {positions}.")
    if mode == "last":
        null_rank = x[missing_rows[0]][3]
        trail = sum(row[3] > null_rank for row in x[VISIBLE:])
        print(f"{label}: {trail} omitted rows trail the tied nulls on Spearman #DEG in x.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", nargs="?", type=Path,
                        default=Path(__file__).resolve().parent)
    parser.add_argument("--archive", type=Path, help="optional saved official leaderboard HTML")
    args = parser.parse_args()
    _, scores, missing_rows = read_public_inputs(args.board)
    final = sorted(read_rows(args.board / "final50.csv"), key=lambda row: int(row["final_position"]))
    check([int(row["final_position"]) for row in final] == list(range(1, 51)), "Final roster ranks")
    shown = sorted(int(row["shown"]) for row in final)
    check(shown == [0] * 25 + list(range(1, 26)), "Final roster shown/omitted mapping")
    if args.archive:
        archive_check(args.board, args.archive, final)
    for version in ("hybrid", "final"):
        for mode in ("zero", "last"):
            verify_proxy(args.board, final, version, mode, scores[mode], missing_rows)
    print("PASS: all four Final-projection proxy witness pairs.")


if __name__ == "__main__":
    main()

