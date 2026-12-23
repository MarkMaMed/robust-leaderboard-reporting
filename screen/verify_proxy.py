"""Verify the three-Final-column proxy certificates with exact arithmetic."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from csv import DictReader
from fractions import Fraction
from functools import cache
from itertools import combinations
from pathlib import Path

from verify import (
    DEMAND, METRICS, N_FULL, N_METRICS, N_VISIBLE, 
    check_boundary, check_worlds, competition_ranks, parse_board, records,
    require, strict_int, strict_json,
)


N_FIXED = 3
N_HIDDEN = N_FULL - N_VISIBLE


def raw_fixed(values):
    return tuple((0, Fraction(x) if name == "MAE" else -Fraction(x))
                 for name, x in zip(METRICS[:N_FIXED], values))


def proxy_input(path, metadata):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = DictReader(source)
        require(reader.fieldnames == ["final_position", "shown", *METRICS[:N_FIXED]],
                "Final proxy columns differ")
        rows = list(reader)
    require([int(row["final_position"]) for row in rows] == list(range(1, N_FULL + 1)),
            "Final proxy placements differ")
    visible_positions = {}
    hidden = []
    for row in rows:
        shown = int(row["shown"])
        require(0 <= shown <= N_VISIBLE, f"Final proxy has invalid visible index {shown}")
        if shown:
            require(shown not in visible_positions, "Final proxy has duplicate visible team")
            visible_positions[shown] = int(row["final_position"])
        else:
            hidden.append(raw_fixed(row[k] for k in METRICS[:N_FIXED]))
    require(len(hidden) == N_HIDDEN and len(visible_positions) == N_VISIBLE, "Final proxy roster differs")
    require([visible_positions[i] for i in range(1, N_VISIBLE + 1)] == metadata["visible_final_positions"],
            "Final proxy displayed-team mapping differs from cutoff metadata")
    boundary = raw_fixed(records(metadata["boundary_scores"], "#51 fixed scores", N_FIXED))
    return tuple(hidden), boundary


def replay_proxy(world_data, entrant, cuts, prefix, boundary):
    world, _, tier_ranks = world_data
    merged = tuple(fixed + tuple(2 * rank for rank in row[N_FIXED:])
                   for fixed, row in zip(prefix, world))
    after = tuple(map(sum, competition_ranks(merged)))
    survivors = [row for i, row in enumerate(merged) if i != entrant]
    boundary_row = boundary + tuple(2 * ranks[k] - 1 if k < len(ranks) else 2*N_FULL + 1
                                    for k, ranks in zip(cuts[N_FIXED:], tier_ranks[N_FIXED:]))
    survivors.append(boundary_row)
    before = tuple(map(sum, competition_ranks(survivors)))
    return before[:entrant] + (None,) + before[entrant:], after


def endpoints(data, label):
    a, b, c, d = tuple(strict_int(x, 0, N_VISIBLE - 1, label)
                       for x in records(data, label, 4))
    require(a < b and c < d and (a, b) < (c, d), f"{label}: endpoints are not ordered distinct pairs")
    return a, b, c, d


def proof_for(key, coeffs, base, unknown_cut_rows, label):
    a, b, c, d, cap_x, cap_y = key
    ordered = [base[i+1] - base[i] - 1 for i in range(N_VISIBLE - 1)]
    fixed = sum(y*z for y, z in zip(coeffs, ordered + [base[a] - base[b] + cap_x,
                                                        base[c] - base[d] + cap_y]))
    weight = [0] * N_VISIBLE
    for i, multiplier in enumerate(coeffs[:N_VISIBLE - 1]):
        weight[i] -= multiplier
        weight[i+1] += multiplier
    weight[a] += coeffs[-2]
    weight[b] -= coeffs[-2]
    weight[c] += coeffs[-1]
    weight[d] -= coeffs[-1]
    extra = N_HIDDEN * sum(max(sum(w*t for w, t in zip(weight, cut)) for cut in column)
                           for column in unknown_cut_rows)
    require(fixed + extra < 0, f"{label}: exclusion is not a strict contradiction ({fixed + extra})")


def verify_proxy(mode, root, board_path, metadata, hidden, boundary, alternate=None):
    board = parse_board(board_path, mode) if alternate is None else alternate
    record = strict_json(root / (mode + "_proxy.json"))
    orders, worlds = check_worlds(record["worlds"], board, mode + " proxy")
    prefix = tuple(row[:N_FIXED] for row in board) + hidden
    fixed_ranks = competition_ranks(prefix)
    for w, (world, _, _) in enumerate(worlds):
        require(tuple(row[:N_FIXED] for row in world) == fixed_ranks,
                f"{mode}: proxy world {w} does not match the three fixed public columns")
    visible_ranks = competition_ranks(board)
    base = tuple(sum(fixed_ranks[i]) + sum(visible_ranks[i][N_FIXED:]) for i in range(N_VISIBLE))
    unknown_caps = tuple(max(col) + 1 for col in orders[N_FIXED:])
    unknown_cut_rows = tuple(tuple(tuple(int(tier >= cut) for tier in column)
                                   for cut in range(cap + 1))
                             for column, cap in zip(orders[N_FIXED:], unknown_caps))
    fixed_changes = tuple(sum(x < score for x, score in zip(boundary, row[:N_FIXED])) for row in board)
    fixed_cuts = tuple(sum(value <= score for value in set(col))
                       for col, score in zip(zip(*prefix[:N_VISIBLE]), boundary))
    postfix_pairs = tuple(combinations(range(N_VISIBLE), 2))

    @cache
    def shifts(pair):
        a, b = pair
        return tuple(tuple(cut[a] - cut[b] for cut in column) for column in unknown_cut_rows)

    @cache
    def joint_shifts(a, b, c, d):
        attainable = {(fixed_changes[a] - fixed_changes[b], fixed_changes[c] - fixed_changes[d])}
        for first, second in zip(shifts((a, b)), shifts((c, d))):
            local = set(zip(first, second))
            attainable = {(a+x, b+y) for a, b in attainable for x, y in local}
        return attainable

    best = {pair: fixed_changes[pair[0]] - fixed_changes[pair[1]]
            + sum(max(column) for column in shifts(pair)) for pair in postfix_pairs}
    negatives = defaultdict(dict)
    for item in records(record["rejected"], f"{mode} proxy rejections"):
        key_data, multipliers = records(item, f"{mode} proxy exclusion", 2)
        *abcd, cap_x, cap_y = records(key_data, f"{mode} proxy exclusion key", 6)
        abcd = endpoints(abcd, f"{mode} proxy exclusion")
        cap_x = strict_int(cap_x, abcd[1] - abcd[0], 2*N_METRICS - DEMAND, "first cap")
        cap_y = strict_int(cap_y, abcd[3] - abcd[2], 2*N_METRICS - DEMAND, "second cap")
        key = (*abcd, cap_x, cap_y)
        label = f"{mode} proxy exclusion {key}"
        weights = tuple(strict_int(x, 0, 2**63 - 1, label)
                        for x in records(multipliers, label, N_VISIBLE + 1))
        require((cap_x, cap_y) not in negatives[abcd], f"{label}: repeated exclusion")
        proof_for(key, weights, base, unknown_cut_rows, label)
        negatives[abcd][cap_x, cap_y] = weights

    positive = set()
    for row in records(record["events"], f"{mode} proxy events"):
        e, a, b, c, d, cuts, k = records(row, f"{mode} proxy event", 7)
        e = strict_int(e, 0, N_VISIBLE - 1, f"{mode} proxy restored team")
        abcd = endpoints([a, b, c, d], f"{mode}, restored team {e+1}")
        key = e, *abcd
        require(e not in abcd, f"{key}: restored team is a reversal endpoint")
        require(key not in positive, f"{mode}: repeated positive event {key}")
        k = strict_int(k, 0, len(worlds) - 1, f"{key} world")
        cuts = records(cuts, f"{key} cuts", N_METRICS)
        for value, cap in zip(cuts[:N_FIXED], fixed_cuts):
            require(strict_int(value, 0, N_VISIBLE, f"{key} fixed cut") == cap,
                    f"{key}: fixed cut differs from the exact boundary score")
        for value, cap in zip(cuts[N_FIXED:], unknown_caps):
            strict_int(value, 0, cap, f"{key} unknown cut")
        before, after = replay_proxy(worlds[k], e, cuts, prefix, boundary)
        require(after == worlds[k][1] and before[a] - before[b] >= DEMAND
                and before[c] - before[d] >= DEMAND and after[a] < after[b] and after[c] < after[d],
                f"{mode}: explicit proxy scoring does not realize event {key}")
        positive.add(key)

    examined = Counter()
    certified_positive = set()
    used = set()
    for e in range(N_VISIBLE):
        losses = tuple(sum(col[e] < col[i] for col in orders) for i in range(N_VISIBLE))
        survivors = [(a, b) for a, b in postfix_pairs if e not in (a, b)]
        bounds = {(a, b): losses[b] - losses[a] - DEMAND for a, b in survivors}
        candidate = [(a, b) for a, b in survivors if best[a, b] + bounds[a, b] >= b - a]
        examined["nominal_joint"] += len(survivors) * (len(survivors) - 1) // 2
        examined["individual_candidates"] += len(candidate)
        for (a, b), (c, d) in combinations(candidate, 2):
            abcd = a, b, c, d
            event = e, *abcd
            examined["separate_candidates"] += 1
            if event in positive:
                certified_positive.add(event)
                continue
            cap_x, cap_y = bounds[a, b], bounds[c, d]
            maxima = negatives.get(abcd, {})
            has_state = False
            for x, y in joint_shifts(*abcd):
                left, right = x + cap_x, y + cap_y
                if left < b-a or right < d-c:
                    continue
                has_state = True
                if (left, right) in maxima:
                    used.add((*abcd, left, right))
                else:
                    dominating = next(((h, k) for h, k in maxima if h >= left and k >= right), None)
                    require(dominating is not None, f"{mode}: unproved event {event}, bounds {(left, right)}")
                    used.add((*abcd, *dominating))
            examined["negative_proof" if has_state else "no_common_state"] += 1
    require(certified_positive == positive, f"{mode}: proxy positive outside the candidate set")
    if alternate is None: require(len(positive) == {"zero": 796, "last": 717}[mode], f"{mode}: unexpected proxy positive total")
    require(len(positive) + examined["negative_proof"] + examined["no_common_state"]
            == examined["separate_candidates"], f"{mode}: incomplete proxy candidate partition")
    counts = Counter(event[0] for event in positive)
    print(f"{mode} proxy: {len(worlds)} verified full worlds, {len(positive)} actual reranked positives, "
          f"{sum(map(len, negatives.values()))} exact exclusion certificates ({len(used)} used)")
    print(f"{mode} proxy: {examined['nominal_joint']} total joint events, "
          f"{examined['individual_candidates']} individual candidates, "
          f"{examined['separate_candidates']} separate joint candidates")
    print(f"{mode} proxy: {examined['no_common_state']} joint candidates excluded by cut enumeration, "
          f"{examined['negative_proof']} by integer inequalities; positives by restored team "
          f"{[counts[i] for i in range(N_VISIBLE)]}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--certificates", type=Path, help="Directory holding zero_proxy.json and last_proxy.json")
    parser.add_argument("--public-board", type=Path)
    args = parser.parse_args()
    public = args.public_board or args.screen.parent / "public_board"
    try:
        cutoff_path = args.screen / "boundary.json"
        check_boundary(cutoff_path)
        metadata = strict_json(cutoff_path)
        hidden, boundary = proxy_input(public / "final50.csv", metadata)
        for mode in ("zero", "last"):
            verify_proxy(mode, args.certificates or args.screen,
                         public / "arc_vcc_2025_generalist_published_25.csv", metadata, hidden, boundary)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"Proxy verification failed: {exc}\n")


if __name__ == "__main__":
    main()

