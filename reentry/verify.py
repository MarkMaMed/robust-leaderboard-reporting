"""Independently replay raw ranks and check every decision by active supports."""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
import csv
import ctypes
import os
import json

import numpy as np


OUT = Path(__file__).resolve().parent
NATIVE = None
if os.environ.get("REENTRY_USE_NATIVE") == "1":
    NATIVE = ctypes.CDLL(str(OUT / "tmp/active_support.so")).weight_feasibility
    NATIVE.argtypes = (ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_int, ctypes.c_int)
    NATIVE.restype = ctypes.c_int


def inputs():
    for path in sorted(Path("inputs").glob("*_performance_top*.csv")):
        tag = path.stem.replace("_performance_top", "_")
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            metrics = [key for key in reader.fieldnames if key.startswith("Rank_")]
            cases = defaultdict(dict)
            names = set()
            for row in reader:
                key = (row["DataSet"], row["op"])
                name = row["method"]
                assert name not in cases[key]
                cases[key][name] = [int(Fraction(row[col])) for col in metrics]
                names.add(name)
        complete = [case for _, case in sorted(cases.items()) if case.keys() == names]
        if tag.startswith("genetic"):
            names.remove("CPA")
        names = sorted(names)
        yield tag, np.array([[case[name] for name in names] for case in complete]).transpose(0, 2, 1), names


def rerank(raw, omit):
    methods = [i for i in range(raw.shape[2]) if i != omit]
    panel = raw[:, :, methods]
    orders = np.argsort(panel, axis=2, kind="stable")
    sorted_ranks = np.take_along_axis(panel, orders, axis=2)
    beginning = np.concatenate((np.ones((*sorted_ranks.shape[:2], 1), dtype=bool),
                                sorted_ranks[:, :, 1:] != sorted_ranks[:, :, :-1]), axis=2)
    competition = np.maximum.accumulate(beginning * np.arange(1, len(methods) + 1), axis=2)
    rank_values = np.take_along_axis(competition, np.argsort(orders, axis=2), axis=2)
    return dict(zip(methods, rank_values.sum(axis=0).T.tolist()))


def determinant(rows):
    size = len(rows)
    if size == 0:
        return 1
    if size == 1:
        return rows[0][0]
    if size == 2:
        return rows[0][0] * rows[1][1] - rows[0][1] * rows[1][0]
    return sum((-1) ** i * value * determinant([row[:i] + row[i + 1:] for row in rows[1:]])
               for i, value in enumerate(rows[0]) if value)


@lru_cache(maxsize=80000)
def null_positive(rows):
    size = len(rows) + 1
    cofactors = tuple((-1) ** i * determinant([row[:i] + row[i + 1:] for row in rows])
                      for i in range(size))
    if min(cofactors) > 0:
        return cofactors
    if max(cofactors) < 0:
        return tuple(-x for x in cofactors)
    return ()


def feasibility_python(rows, strict=()):
    """Check vertices with each support size k via k-1 active rows."""
    if any(max(row) < 0 for row in rows):
        return False, False
    weak = False
    slack = set(strict)
    g = len(rows[0])

    def accept(values):
        nonlocal weak
        if min(values) < 0:
            return False
        weak = True
        slack.difference_update(i for i in strict if values[i] > 0)
        return not slack

    for values in zip(*rows):
        if accept(values):
            return True, True
    for size in range(2, min(len(rows) + 1, g) + 1):
        for columns in combinations(range(g), size):
            subset = [tuple(row[j] for j in columns) for row in rows]
            # An active row at strictly positive coordinates must change sign;
            # an all-zero row cannot help span the required rank.
            spanning = [row for row in subset if min(row) < 0 < max(row)]
            for active in combinations(spanning, size - 1):
                vector = null_positive(active)
                if not vector:
                    continue
                values = [sum(x * y for x, y in zip(row, vector)) for row in subset]
                if accept(values):
                    return True, True
    return weak, False


def old_region_max_numerator(qualifier, objective):
    """Sign of the maximum objective on the simplex clipped by one row."""
    best = max(objective[i] for i, x in enumerate(qualifier) if x >= 0)
    if best > 0:
        return best
    for i, x in enumerate(qualifier):
        if x <= 0:
            continue
        for j, y in enumerate(qualifier):
            if y < 0:
                best = max(best, x * objective[j] - y * objective[i])
                if best > 0:
                    return best
    return best


def feasibility(rows, strict=()):
    if len(rows) == 2 and strict in ((), (1,)):
        value = old_region_max_numerator(*rows)
        return value >= 0, value > 0 if strict else value >= 0
    if NATIVE is None:
        return feasibility_python(rows, strict)
    g = len(rows[0])
    values = (ctypes.c_int64 * (len(rows) * g))(*(x for row in rows for x in row))
    result = NATIVE(values, g, len(rows), sum(1 << i for i in strict))
    return result >= 1, result == 2


def verify_native():
    if NATIVE is None:
        return
    from random import Random
    rand = Random(23107)
    for _ in range(2000):
        g, size = rand.randrange(1, 7), rand.randrange(2, 5)
        strict = tuple(i for i in range(size) if rand.randrange(2))
        rows = [tuple(rand.randrange(-4, 5) for _ in range(g)) for _ in range(size)]
        values = (ctypes.c_int64 * (size * g))(*(x for row in rows for x in row))
        result = NATIVE(values, g, size, sum(1 << i for i in strict))
        assert (result >= 1, result == 2) == feasibility_python(rows, strict)


def transforms(vector, space):
    total = sum(vector)
    if space == "equal":
        return (total,), len(vector)
    if space == "near":
        return tuple(3 * total + len(vector) * x for x in vector), 4 * len(vector)
    assert space == "simplex"
    return vector, 1


def gap_vector(sums, pair):
    a, b = pair
    return tuple(y - x for x, y in zip(sums[a], sums[b]))


def decision_hash(directions, edges):
    payload = [sorted(directions), sorted(sorted(edge) for edge in edges)]
    return sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def check_witnesses(raw_by_view):
    witnesses = json.loads((OUT / "witnesses.json").read_text())
    for witness in witnesses:
        raw, names, all_ranks = raw_by_view[witness["view"]]
        before = all_ranks[names.index(witness["entrant"])]
        after = all_ranks[None if witness["exit"] is None else names.index(witness["exit"])]
        w = [Fraction(x, sum(witness["weights_proportional_to"])) for x in witness["weights_proportional_to"]]
        assert len(w) == raw.shape[1] and min(w) >= 0 and sum(w) == 1
        if witness["space"] == "near":
            assert min(w) >= Fraction(3, 4 * len(w))
        if witness["space"] == "equal":
            assert len(set(w)) == 1
        for direction in witness["directions"]:
            pair = tuple(names.index(direction[endpoint]) for endpoint in ("a", "b"))
            old_gap, post_gap = (sum(x * y for x, y in zip(gap_vector(sums, pair), w)) / len(raw)
                                 for sums in (before, after))
            assert old_gap == Fraction(direction["old_gap"]) >= Fraction(witness["margin"])
            assert post_gap == Fraction(direction["post_gap"]) <= 0
            assert witness["rule"] != "strict" or post_gap < 0
    return len(witnesses)


def rows_by_keys(name, fields):
    with (OUT / name).open(newline="") as stream:
        return {tuple(row[field] for field in fields): row for row in csv.DictReader(stream)}


def verify():
    verify_native()
    update_keys = ["view", "entrant", "space", "margin", "rule", "exit"]
    roster_keys = ["view", "entrant", "space", "margin", "rule", "update_cap"]
    updates = rows_by_keys("updates.csv", update_keys)
    rosters = rows_by_keys("rosters.csv", roster_keys)
    raw_by_view = {}
    count_updates = count_rosters = count_pairs = 0
    for tag, raw, names in inputs():
        m = len(names)
        all_ranks = {omitted: rerank(raw, omitted) for omitted in [None, *range(m)]}
        raw_by_view[tag] = raw, names, all_ranks
        for entrant in range(m):
            pairs = list(permutations(sorted(all_ranks[entrant]), 2))
            for space in ("simplex", "near", "equal"):
                for denom in (4, 10):
                    margin = f"1/{denom}"
                    old = {}
                    for pair in pairs:
                        vertex, divisor = transforms(gap_vector(all_ranks[entrant], pair), space)
                        row = tuple(denom * x - len(raw) * divisor for x in vertex)
                        if max(row) >= 0:
                            old[pair] = row
                    jointly_old = {pair_pair for pair_pair in combinations(old, 2)
                                   if feasibility([old[pair] for pair in pair_pair])[0]}
                    previous = {rule: [set(), set(), 0, 0, 0, 0]
                                for rule in ("weak", "strict")}
                    exits = [None, *sorted(all_ranks[entrant])]
                    for leaving in exits:
                        live = {pair for pair in old if leaving not in pair}
                        possible_count = sum(i in live and j in live for i, j in jointly_old)
                        post = {}
                        marginal = {rule: set() for rule in previous}
                        pairs_lost = {rule: set() for rule in previous}
                        for pair in live:
                            new, _ = transforms(gap_vector(all_ranks[leaving], pair), space)
                            adverse = tuple(-x for x in new)
                            weak, strict = feasibility([old[pair], adverse], (1,))
                            if weak:
                                post[pair] = adverse
                                marginal["weak"].add(pair)
                            if strict:
                                marginal["strict"].add(pair)
                        for left, right in combinations(sorted(marginal["weak"]), 2):
                            if (left, right) not in jointly_old:
                                continue
                            count_pairs += 1
                            weak, strict = feasibility([old[left], old[right], post[left], post[right]], (2, 3))
                            if weak:
                                pairs_lost["weak"].add((left, right))
                            if strict:
                                pairs_lost["strict"].add((left, right))
                        for rule in previous:
                            key = (tag, names[entrant], space, margin, rule)
                            visited = updates.pop((*key, "" if leaving is None else names[leaving]))
                            assert visited["decisions_sha256"] == decision_hash(marginal[rule], pairs_lost[rule]), (*key, leaving)
                            for col, expected in (
                                ("eligible_direction_checks", len(live)),
                                ("jointly_eligible_pair_checks", possible_count),
                                ("marginal_update_checks", len(marginal[rule])),
                                ("simultaneous_update_checks", len(pairs_lost[rule])),
                            ):
                                assert int(visited[col]) == expected, (*key, leaving, col, expected)
                            count_updates += 1
                            state = previous[rule]
                            state[0].update(marginal[rule])
                            state[1].update(pairs_lost[rule])
                            state[2] += len(live)
                            state[3] += possible_count
                            state[4] += len(marginal[rule])
                            state[5] += len(pairs_lost[rule])
                            if leaving is not None and leaving != exits[-1]:
                                continue
                            cap = "entry_only" if leaving is None else "entry_up_to_one_exit"
                            roster = rosters.pop((*key, cap))
                            assert roster["union_sha256"] == decision_hash(*state[:2]), (*key, cap)
                            for col, expected in (
                                ("directed_candidates", len(pairs)),
                                ("eligible_directions", len(old)),
                                ("eligible_direction_pairs", len(old) * (len(old) - 1) // 2),
                                ("jointly_eligible_direction_pairs", len(jointly_old)),
                                ("updates", 1 if leaving is None else m),
                                ("marginal_losses", len(state[0])),
                                ("simultaneous_pairs", len(state[1])),
                                ("eligible_direction_checks", state[2]),
                                ("jointly_eligible_pair_checks", state[3]),
                                ("marginal_update_checks", state[4]),
                                ("simultaneous_update_checks", state[5]),
                                ("rosters_with_loss", int(bool(state[0]))),
                                ("rosters_with_pair", int(bool(state[1]))),
                            ):
                                assert int(roster[col]) == expected, (*key, cap, col, expected)
                            count_rosters += 1
        print(tag, count_updates, count_rosters, count_pairs, flush=True)
    assert not rosters and not updates
    witnesses = check_witnesses(raw_by_view)
    report = {"matched_update_rows": count_updates, "matched_roster_unions": count_rosters,
              "checked_pair_feasibility_calls": count_pairs, "raw_rerank_witnesses": witnesses}
    (OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    verify()
