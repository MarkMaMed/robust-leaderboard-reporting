"""Verify the tighter one-score construction directly from an exported score CSV."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path

FULL = (Fraction(0), Fraction(1))
NEAR = (Fraction(3, 8), Fraction(5, 8))
CENTER = Fraction(1, 2)


def read_table(path):
    cases = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source)
        assert rows.fieldnames == ["case", "candidate", "metric_1", "metric_2"], "Unexpected score schema"
        for row in rows:
            case, name = int(row["case"]), row["candidate"]
            assert name not in cases[case], (case, name, "duplicate score row")
            cases[case][name] = int(row["metric_1"]), int(row["metric_2"])
    assert sorted(cases) == list(range(1, len(cases) + 1)), "Unexpected case indices"
    return cases


def ordering(scores, metric, roster):
    assert len({scores[name][metric] for name in roster}) == len(roster), "Tied raw scores"
    return sorted(roster, key=lambda name: scores[name][metric])


def rank_sums(table):
    roster = set(table[1])
    assert {"B", "entry"} <= roster
    incumbents = roster - {"entry"}
    ranks = {name: [0, 0] for name in incumbents}
    inserted = {name: [0, 0] for name in incumbents}
    cases = {}
    changed = []
    different_cells = []
    rank_distance = released_distance = 0
    for case, scores in table.items():
        assert set(scores) == roster
        assert scores["entry"][0] == scores["entry"][1]
        different_cells.extend((case, name, *scores[name]) for name in roster if scores[name][0] != scores[name][1])
        before = tuple(ordering(scores, j, incumbents) for j in range(2))
        after = tuple(ordering(scores, j, roster) for j in range(2))
        if before[0] != before[1]:
            changed.append(case)
        cases[case] = tuple({name: i for i, name in enumerate(seq)} for seq in before)
        for name in incumbents:
            for j in range(2):
                ranks[name][j] += cases[case][j][name]
                inserted[name][j] += after[j].index(name)
        rank_distance += sum((scores[a][0] < scores[b][0]) != (scores[a][1] < scores[b][1])
                             for a, b in combinations(sorted(incumbents), 2))
        released_distance += sum((scores[a][0] < scores[b][0]) != (scores[a][1] < scores[b][1])
                                 for a, b in combinations(sorted(roster), 2))
        assert (after[0].index("entry"), before[0] != before[1]) == (
            after[1].index("entry"), after[0] != after[1]
        )
    return incumbents, ranks, inserted, cases, changed, different_cells, rank_distance, released_distance


def at(x, line):
    first, second = line
    return second + x * (first - second)


def lead(sums, first, second):
    return tuple(b - a for a, b in zip(sums[first], sums[second]))


def max_drop(cases, a, b, size):
    totals = [0, 0]
    for columns in cases.values():
        for j, positions in enumerate(columns):
            x, y = positions[a], positions[b]
            # Compare every legal insertion rank against old rank differences.
            decrease = max(
                (y - x) - ((y + int(cut <= y)) - (x + int(cut <= x)))
                for cut in range(size + 1)
            )
            totals[j] += decrease
    return tuple(totals)


def check(path):
    table = read_table(path)
    incumbents, old, new, cases, changed, cells, kendall, released = rank_sums(table)
    a_group = sorted((i for i in incumbents if i.startswith("A")), key=lambda i: int(i[1:]))
    r = len(a_group)
    assert r >= 2 and set(incumbents) == {
        "B", *(f"A{i}" for i in range(1, r + 1)), *(f"C{i}" for i in range(1, 4 * r + 1))
    }
    assert len(changed) == len(cells) == 1 and cells[0][0] == changed[0] and cells[0][1] == "B"
    assert kendall == released == 4 * r
    n, size = len(table), len(incumbents)
    tau = Fraction(n, 4)
    all_old = {p: lead(old, *p) for p in permutations(sorted(incumbents), 2)}
    expected = {(a, "B") for a in a_group}
    for domain in (FULL, NEAR):
        qualified = {p for p, values in all_old.items() if max(at(x, values) for x in domain) >= tau}
        assert qualified == expected, (domain, qualified)
    equal = {p for p, line in all_old.items() if at(CENTER, line) >= tau}
    largest_center_fluctuation = max(abs(at(w, line) - at(CENTER, line))
                                    for w in NEAR for line in all_old.values())
    associated_center_fluctuation = max(abs(at(w, all_old[p]) - at(CENTER, all_old[p]))
                                        for w in NEAR for p in expected)
    print(f"r={r}, n={n}, incumbents={size}, changed_case={changed[0]}, raw_cell={cells[0][1:]}, "
          f"Kendall={kendall}, after_entry_Kendall={released}")
    print(f"Near-equal deviations from center: max all directed gaps={largest_center_fluctuation}, "
          f"max qualified-family gap={associated_center_fluctuation}")

    roots = []
    for a in a_group:
        p = a, "B"
        before, after = all_old[p], lead(new, *p)
        decrease = tuple(s - t for s, t in zip(before, after))
        assert decrease == max_drop(cases, *p, size) and decrease[0] == decrease[1]
        slope = before[0] - before[1]
        assert slope == after[0] - after[1] and slope > 0
        left = (tau - before[1]) / slope
        right = Fraction(-after[1], slope)
        assert NEAR[0] <= left < right <= NEAR[1]
        midpoint = (left + right) / 2
        assert at(left, before) == tau and at(right, after) == 0
        margins = (at(midpoint, before) - tau, -at(midpoint, after))
        assert min(margins) > 0
        at_left_after = -at(left, after)
        at_right_before = at(right, before) - tau
        assert min(at_left_after, at_right_before) > 0
        roots.append((left, right, before, after))
        print(f"{a}: old={before}, new={after}, largest_drop_in_each_metric={decrease}, "
              f"qualification={left}, loss_zero={right}, midpoint={midpoint}, "
              f"midpoint_margins={tuple(map(str, margins))}, left_reversal={at_left_after}, "
              f"right_qualification={at_right_before}, "
              f"center_old={at(CENTER, before)}, center_new={at(CENTER, after)}")
    for (_, right, _, after), (left, _, before, _) in zip(roots, roots[1:]):
        assert right < left
        gap_midpoint = (right + left) / 2
        assert at(gap_midpoint, after) > 0 and at(gap_midpoint, before) < tau
        print(f"Gap midpoint {gap_midpoint}: preceding updated lead={at(gap_midpoint, after)}, "
              f"next qualification deficit={tau - at(gap_midpoint, before)}")

    weak = sorted(a for a, b in equal if at(CENTER, lead(new, a, b)) <= 0)
    strict = sorted(a for a, b in equal if at(CENTER, lead(new, a, b)) < 0)
    assert len(weak) <= 1 and len(strict) <= 1
    biggest_center_drop = max(at(CENTER, max_drop(cases, a, b, size)) for a, b in equal)
    print(f"Equal qualified={sorted(a for a, _ in equal)}, weak={weak}, strict={strict}, "
          f"largest_center_update_drop={biggest_center_drop}")
    print("Both continuum domains: a per-reader positive budget admits all directions; "
          "the across-reader budget k admits at most min(k,r), attained.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python assertions")
    check(args.csv)


if __name__ == "__main__":
    main()

