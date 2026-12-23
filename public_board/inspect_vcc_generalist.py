import csv
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METRICS = ("DES", "PDS", "MAE", "spearman_deg", "spearman_lfc", "AUPRC", "pearson_delta")
ENTRANT = "Lingshu-Cell"
PAPER_ALIASES = {"BM_xTVCBM": "BM_xTVC", "Xcompass": "XCompas"}


def read_scores(filename, aliases):
    with (ROOT / filename).open(newline="", encoding="utf-8") as input_file:
        return {aliases.get(row["team"], row["team"]): row for row in csv.DictReader(input_file)}


def mean_ranks(rows, midranks=False):
    ranks = {team: {} for team in rows}
    for metric in METRICS:
        direction = 1 if metric == "MAE" else -1
        values = {team: direction * Decimal(row[metric] or "0") for team, row in rows.items()}
        for team, value in values.items():
            better = sum(other < value for other in values.values())
            tied_with = sum(other == value for other in values.values()) - 1
            ranks[team][metric] = 1 + better + (Fraction(tied_with, 2) if midranks else 0)
    means = {team: Fraction(sum(ranks[team].values()), len(METRICS)) for team in rows}
    return ranks, means


def compare_pairs(before, after):
    transitions = Counter()
    for first, second in combinations(before, 2):
        old = before[first] - before[second]
        new = after[first] - after[second]
        if old * new < 0:
            transitions["strict_reversal"] += 1
        elif old * new > 0:
            transitions["same_strict_order"] += 1
        elif old:
            transitions["order_to_tie"] += 1
        elif new:
            transitions["tie_to_order"] += 1
        else:
            transitions["tie_to_tie"] += 1
    return transitions


official = read_scores("arc_vcc_2025_generalist_published_25.csv", {})
paper = read_scores("lingshu_cell_arxiv_v1_table_b1_26.csv", PAPER_ALIASES)
assert len(official) == 25 and len(paper) == 26
assert set(paper) - {ENTRANT} == set(official)

missing = []
for team, row in official.items():
    for metric in METRICS:
        public_value = row[metric]
        reported_value = Decimal(paper[team][metric])
        if not public_value:
            assert metric == "spearman_deg" and reported_value == 0
            missing.append(team)
        else:
            assert Decimal(public_value).quantize(reported_value, rounding=ROUND_HALF_UP) == reported_value
assert len(missing) == 6
print("Official values matching Table B1 after rounding:", 25 * len(METRICS) - len(missing))
print("Official null Spearman #DEG matched to Table B1 zeros:", ", ".join(sorted(missing)))

paper_ranks, paper_means = mean_ranks(paper)
for team, row in paper.items():
    assert all(paper_ranks[team][metric] == int(row[metric + "_rank"]) for metric in METRICS)
    assert round(paper_means[team], 1) == Fraction(row["reported_average_rank"])
print("Table B1 rows and criterion ranks reproduced:", len(paper), len(paper) * len(METRICS))

hybrid = {**official, ENTRANT: paper[ENTRANT]}
for label, matrix in (("Table B1 rounded", paper), ("Official full precision plus paper entrant", hybrid)):
    incumbents = {team: row for team, row in matrix.items() if team != ENTRANT}
    for midranks in (False, True):
        _, before = mean_ranks(incumbents, midranks)
        _, after = mean_ranks(matrix, midranks)
        counts = compare_pairs(before, after)
        assert sum(counts.values()) == 300
        winner_before = min(before, key=before.get)
        winner_after = min(after, key=after.get)
        print(
            label,
            "midranks" if midranks else "competition ranks",
            {key: counts[key] for key in ("strict_reversal", "tie_to_order", "order_to_tie", "tie_to_tie", "same_strict_order")},
        )
        print(
            "Best before", winner_before, before[winner_before],
            "after", winner_after, after[winner_after],
            "former best after", after[winner_before],
        )

