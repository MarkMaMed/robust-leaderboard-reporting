"""Re-rank three pairs of Arc screening histories in each missing-score convention."""

import argparse
from bisect import bisect_right
from collections import Counter
import csv
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path


METRICS = ("DES", "PDS", "MAE", "spearman_deg", "spearman_lfc", "AUPRC", "pearson_delta")
N_VISIBLE = 25
N_FINAL = 50
# Displayed teams and reversal endpoints below are one-based. Worlds are
# zero-based certificate indices. Each cut counts distinct visible tiers ahead.
EXAMPLES = {
    "zero": (
        ("original", 0, 1, 5, (16, 0, 10, 24), (16, 18, 10, 24), ((2, 3), (19, 21))),
        ("one visible team", 0, 1, 5, (16, 23, 21, 24), (16, 22, 21, 24), ((19, 20), (19, 21))),
        ("one visible tier, disjoint", 4, 3, 4, (17, 22, 21, 24), (16, 22, 21, 24), ((6, 7), (19, 20))),
    ),
    "last": (
        ("original", 2, 1, 5, (18, 0, 10, 24), (18, 18, 10, 24), ((2, 3), (19, 21))),
        ("one visible team", 2, 1, 5, (18, 23, 21, 24), (18, 22, 21, 24), ((19, 20), (19, 21))),
        ("one visible tier, disjoint", 13, 1, 4, (19, 5, 21, 11), (18, 5, 21, 11), ((6, 7), (19, 20))),
    ),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def ranks(rows):
    result = []
    for column in zip(*rows):
        offset = 1
        lookup = {}
        for score, count in sorted(Counter(column).items()):
            lookup[score] = offset
            offset += count
        result.append([lookup[score] for score in column])
    return tuple(zip(*result))


def oriented(values, mode):
    scores = []
    for name, value in zip(METRICS, values):
        if value == "" and mode == "last":
            scores.append((1, Fraction(0)))
        else:
            score = Fraction(value or "0")
            scores.append((0, score if name == "MAE" else -score))
    return tuple(scores)


def read_published(board, mode):
    with board.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        check(reader.fieldnames == ["team", "official_placement", *METRICS], "visible columns differ")
        displayed = list(reader)
    check([int(r["official_placement"]) for r in displayed] == list(range(1, 26)),
          "visible places differ")
    return tuple(oriented([r[m] for m in METRICS], mode) for r in displayed)


def read_final(path, metadata):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        check(reader.fieldnames == ["final_position", "shown", *METRICS[:3]], "Final columns differ")
        rows = list(reader)
    check([int(row["final_position"]) for row in rows] == list(range(1, 51)), "Final positions differ")
    known = {}
    hidden = []
    for row in rows:
        shown = int(row["shown"])
        check(0 <= shown <= N_VISIBLE and shown not in known, "invalid or repeated visible index")
        if shown:
            known[shown] = int(row["final_position"])
        else:
            hidden.append(oriented([row[x] for x in METRICS[:3]], "zero"))
    check(len(hidden) == 25 and [known[i] for i in range(1, 26)] == metadata["visible_final_positions"],
          "hidden roster or displayed Final positions differ")
    threshold = [Fraction(x) for x in metadata["cutoff_scores"]]
    check(len(threshold) == 3 and threshold[0] > threshold[1] > threshold[2], "Final boundary is not strict")
    check(len(metadata["boundary_scores"]) == 3, "wrong number of fixed incoming scores")
    return tuple(hidden), oriented(metadata["boundary_scores"], "zero")


def lfc_embedding(world, displayed):
    # Interpolate one complete synthetic LFC column between exact displayed
    # score anchors. Both counterfactuals use this same hidden-score completion.
    anchors = {0: Fraction(-1), N_FINAL + 1: Fraction(1)}
    for cert, public in zip(world, displayed):
        check(public[4][0] == 0, "LFC column unexpectedly missing")
        anchors[cert[4]] = public[4][1]
    labels = sorted(anchors)
    check(all(anchors[a] < anchors[b] for a, b in zip(labels, labels[1:])),
          "LFC anchors are not strictly ordered within (-1,1)")
    scores = {}
    for label in {row[4] for row in world}:
        i = bisect_right(labels, label) - 1
        a, b = labels[i:i+2]
        scores[label] = anchors[a] + (anchors[b] - anchors[a]) * Fraction(label-a, b-a)
    return scores


def incoming_score(visible_tiers, embedding, cuts):
    extra = []
    for index, (tiers, k) in enumerate(zip(visible_tiers, cuts), 3):
        check(type(k) is int and 0 <= k <= len(tiers), "incoming cut outside its visible levels")
        first_beaten = tiers[k] if k < len(tiers) else N_FINAL + 1
        if index == 4:
            previous = max((score for label, score in embedding.items() if label < first_beaten),
                           default=Fraction(-1))
            following = embedding.get(first_beaten, Fraction(1))
            extra.append((previous + following) / 2)
        else:
            extra.append(2 * first_beaten - 1)
    return tuple(extra)


def run_example(mode, example, certificates, displayed, hidden, boundary, metadata):
    label, world_id, restored, metric, off, on, expected = example
    world = tuple(tuple(row) for row in certificates["worlds"][world_id])
    check(len(world) == N_FINAL and all(len(row) == len(METRICS)
          and all(type(value) is int and 1 <= value <= N_FINAL for value in row) for row in world),
          "world certificate is not a full integer rank matrix")
    check(ranks(world) == world, "supplied world fails competition-rank validation")
    check(ranks(displayed) == ranks(world[:N_VISIBLE]), "public metric orders differ")
    full_prefix = tuple(row[:3] for row in displayed) + hidden
    check(tuple(row[:3] for row in world) == ranks(full_prefix), "three Final-proxy columns differ")
    lfc = lfc_embedding(world, displayed)
    full = tuple(fixed + (2*row[3], lfc[row[4]], 2*row[5], 2*row[6])
                 for fixed, row in zip(full_prefix, world))
    check(ranks(full) == world, "exact-score completion changes a rank")
    after = tuple(map(sum, ranks(full)))
    check(all(a < b for a, b in zip(after[:N_VISIBLE-1], after[1:N_VISIBLE]))
          and after[N_VISIBLE-1] < min(after[N_VISIBLE:]), "restored 25-place order is invalid")
    e = restored - 1
    survivors = full[:e] + full[e+1:]
    visible_tiers = tuple(sorted(set(col)) for col in zip(*(row[3:] for row in world[:N_VISIBLE])))
    off_scores = incoming_score(visible_tiers, lfc, off)
    on_scores = incoming_score(visible_tiers, lfc, on)
    check([i for i, (a, b) in enumerate(zip(off, on), 4) if a != b] == [metric]
          and [i for i, (a, b) in enumerate(zip(off_scores, on_scores), 4) if a != b] == [metric],
          "counterfactuals change more than the specified metric")

    def updated(incoming):
        values = tuple(map(sum, ranks(survivors + (boundary + incoming,))))
        return values[:e] + (None,) + values[e:]

    stays = [i for i in range(N_VISIBLE) if i != e]
    before_off = updated(off_scores)
    before_on = updated(on_scores)

    def reversals(before):
        return tuple((a+1, b+1) for a, b in combinations(stays, 2)
                     if after[a] < after[b] and before[a] - before[b] >= 2)

    check(reversals(before_off) == () and reversals(before_on) == expected,
          f"{mode} {label}: reranking does not give the expected 0 to 2 result")
    j = metric - 4
    low, high = sorted([off[j], on[j]])
    crossed_scores = visible_tiers[j][low:high]
    crossed = [i+1 for i, row in enumerate(world[:N_VISIBLE]) if row[metric-1] in crossed_scores]
    if label == "one visible team":
        check(high - low == len(crossed) == 1 and len(visible_tiers[j]) == N_VISIBLE,
              "the adjacent LFC example crosses more than one displayed team")
    if label == "one visible tier, disjoint":
        check(high - low == 1 and len({i for edge in expected for i in edge}) == 4,
              "the adjacent tier example does not give two disjoint reversals")
    print(f"{mode} {label}: world {world_id}, restored Generalist {restored} "
          f"(Final {metadata['visible_final_positions'][e]}), {METRICS[metric-1]} "
          f"cut {off[j]} -> {on[j]}, crossed places {crossed}; 0 -> 2")
    if metric == 5:
        print(f"  Exact synthetic #51 LFC scores (off/on): {-off_scores[1]} / {-on_scores[1]}")
    for a, b in expected:
        u, v = a - 1, b - 1
        print(f"  {a} over {b}: before gap off/on "
              f"{before_off[u]-before_off[v]}/{before_on[u]-before_on[v]}, "
              f"restored gap {after[u]-after[v]} (rank-sum units)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--public-board", type=Path)
    args = parser.parse_args()
    public = args.public_board or args.screen.parent / "public_board"
    try:
        metadata = json.loads((args.screen / "boundary.json").read_text(encoding="utf-8"))
        hidden, boundary = read_final(public / "final50.csv", metadata)
        for mode, examples in EXAMPLES.items():
            published = read_published(public / "arc_vcc_2025_generalist_published_25.csv", mode)
            certificates = json.loads((args.screen / (mode + "_proxy.json")).read_text(encoding="utf-8"))
            for example in examples:
                run_example(mode, example, certificates, published, hidden, boundary, metadata)
    except (ValueError, OSError, TypeError, KeyError, IndexError) as exc:
        parser.exit(1, f"Boundary replay failed: {exc}\n")


if __name__ == "__main__":
    main()

