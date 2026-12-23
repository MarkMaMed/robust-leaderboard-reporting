"""Verify the all-unknown incoming-row screen certificates from public ranks."""

from argparse import ArgumentParser
from collections import Counter
from csv import DictReader
from fractions import Fraction
from functools import cache
from itertools import combinations
from pathlib import Path
import json


N_VISIBLE = 25
N_FULL = 50
N_METRICS = 7
PLACEMENT_FIELDS = ("team", "official_placement")
METRICS = ("DES", "PDS", "MAE", "spearman_deg", "spearman_lfc", "AUPRC", "pearson_delta")
DEMAND = 2


class InvalidCertificate(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise InvalidCertificate(message)


def strict_int(value, low, high, label):
    require(type(value) is int and low <= value <= high, f"{label}: invalid integer {value!r}")
    return value


def records(value, label, length=None):
    require(type(value) is list and (length is None or len(value) == length),
            f"{label}: invalid list")
    return value


def strict_json(path):
    def object_pairs(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), f"{path.name}: duplicate object key")
        return result

    def invalid_number(value):
        raise InvalidCertificate(f"{path.name}: non-integer JSON number {value}")

    with path.open(encoding="utf-8") as source:
        return json.load(source, object_pairs_hook=object_pairs, parse_float=invalid_number,
                         parse_constant=invalid_number)


def parse_board(path, mode):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = DictReader(source)
        require(tuple(reader.fieldnames or ()) == PLACEMENT_FIELDS + METRICS, "board columns differ")
        rows = list(reader)
    require(len(rows) == N_VISIBLE and len({row["team"] for row in rows}) == N_VISIBLE,
            "board roster differs")
    require([int(row["official_placement"]) for row in rows] == list(range(1, N_VISIBLE + 1)),
            "board placement sequence differs")
    require(all(None not in row and all(v is not None for v in row.values()) for row in rows),
            "board has a malformed row")
    scores = []
    for row in rows:
        oriented = []
        for metric in METRICS:
            value = row[metric]
            if not value and mode == "last":
                oriented.append((1, Fraction(0)))
            else:
                score = Fraction(value) if value else Fraction(0)
                oriented.append((0, score if metric == "MAE" else -score))
        scores.append(tuple(oriented))
    return tuple(scores)


def check_boundary(path):
    value = strict_json(path)
    require(type(value) is dict, "boundary metadata must be an object")
    positions = [strict_int(p, 1, N_FULL, "displayed team's Final position")
                 for p in records(value["visible_final_positions"], "Final positions", N_VISIBLE)]
    require(len(set(positions)) == N_VISIBLE, "repeated Final position")
    cutoff = [Fraction(x) for x in records(value["cutoff_scores"], "cutoff scores", 3)]
    require(cutoff[0] > cutoff[1] > cutoff[2], "Final cutoff values do not give a strict replacement")
    # The known three-score proxy is deliberately excluded from the all-unknown model.


def competition_ranks(rows):
    result = []
    for column in zip(*rows):
        ahead = 1
        tier_rank = {}
        for score, count in sorted(Counter(column).items()):
            tier_rank[score] = ahead
            ahead += count
        result.append([tier_rank[score] for score in column])
    return tuple(zip(*result))


def tiers(column):
    key = {value: i for i, value in enumerate(sorted(set(column)))}
    return tuple(key[value] for value in column)


def check_worlds(raw, board, mode):
    visible_orders = tuple(tiers(col) for col in zip(*board))
    worlds = []
    for w, items in enumerate(records(raw, mode + " worlds")):
        label = f"{mode} world {w}"
        world = tuple(tuple(strict_int(x, 1, N_FULL, label)
                            for x in records(row, label + " row", N_METRICS))
                      for row in records(items, label, N_FULL))
        require(competition_ranks(world) == world, f"{label}: invalid competition-rank columns")
        require(tuple(tiers(col) for col in zip(*world[:N_VISIBLE])) == visible_orders,
                f"{label}: visible rank orders or ties differ")
        post = tuple(map(sum, world))
        require(all(a < b for a, b in zip(post[:N_VISIBLE], post[1:N_VISIBLE])),
                f"{label}: published order is not strict")
        require(post[N_VISIBLE-1] < min(post[N_VISIBLE:]),
                f"{label}: a hidden team ties or precedes the last displayed team")
        ranks_on_visible_tiers = tuple(tuple(sorted(set(col))) for col in zip(*world[:N_VISIBLE]))
        worlds.append((world, post, ranks_on_visible_tiers))
    require(bool(worlds), f"{mode}: no full-roster witnesses")
    return visible_orders, tuple(worlds)


def before_sums(world_data, entrant, cuts=None):
    world, _, visible_tier_ranks = world_data
    survivors = [tuple(2 * x for x in row) for i, row in enumerate(world) if i != entrant]
    if cuts is not None:
        # Even keys preserve the entire full roster's order and ties. Odd keys
        # put the boundary team strictly before a visible tier, or after all 50.
        boundary = tuple(2 * ranks[k] - 1 if k < len(ranks) else 2*N_FULL + 1
                         for k, ranks in zip(cuts, visible_tier_ranks))
        survivors.append(boundary)
    reranked = tuple(map(sum, competition_ranks(survivors)))
    return reranked[:entrant] + (None,) + reranked[entrant:]


def check_roster_stats(row, actual, label):
    require(type(row) is dict, f"{label}: malformed roster record")
    for field, value in actual.items():
        supplied = strict_int(row[field], 0, 10**6, f"{label} {field}")
        require(value == supplied, f"{label}: {field} expected {value}, got {supplied}")


def verify(mode, root, board_path):
    board = parse_board(board_path, mode)
    record = strict_json(root / (mode + ".json"))
    require(record["mode"] == mode, f"{mode}: record mode mismatch")
    require(records(record["unresolved"], mode + " unresolved") == [],
            f"{mode}: unresolved rank-world certificates")
    orders, worlds = check_worlds(record["worlds"], board, mode)
    raw_rosters = records(record["rosters"], mode + " rosters", N_VISIBLE)
    tier_counts = tuple(max(run) + 1 for run in orders)
    statistics = Counter()
    coverage = Counter()
    erase_events = []
    post_pairs = tuple(combinations(range(N_VISIBLE), 2))

    @cache
    def pair_shifts(pair):
        a, b = pair
        return tuple(tuple(int(col[a] >= k) - int(col[b] >= k) for k in range(t + 1))
                     for t, col in zip(tier_counts, orders))

    @cache
    def best_separate(pair):
        shifts = pair_shifts(pair)
        cuts = tuple(max(range(len(col)), key=col.__getitem__) for col in shifts)
        return sum(col[k] for col, k in zip(shifts, cuts)), cuts

    @cache
    def states(first, second):
        # Sweep all incoming tie-group cuts jointly and retain all attainable
        # scores, including those that are dominated in both coordinates.
        reachable = {(0, 0)}
        for col, other in zip(pair_shifts(first), pair_shifts(second)):
            local = set(zip(col, other))
            reachable = {(a + c, b + d) for a, b in reachable for c, d in local}
        return reachable

    for e, roster in enumerate(raw_rosters):
        label = f"{mode}, restored team {e+1}"
        require(strict_int(roster["entrant"], 0, N_VISIBLE - 1, label) == e, f"{label}: roster index differs")
        losses = tuple(sum(col[e] < col[i] for col in orders) for i in range(N_VISIBLE))
        needs = {}
        compatible_separate = {}
        erase_pairs = set()
        world_scores = tuple(post for _, post, _ in worlds)
        for a, b in post_pairs:
            if e in (a, b):
                continue
            pair = a, b
            reserve = losses[b] - losses[a]
            requirement = DEMAND + (b - a) - reserve
            separate, cuts = best_separate(pair)
            if requirement > separate:
                continue
            needs[pair] = requirement
            admissible = [k for k, post in enumerate(world_scores)
                          if post[a] - post[b] + reserve + separate >= DEMAND]
            require(bool(admissible), f"{label}: no world proves individual reversal {pair}")
            compatible_separate[pair] = sum(1 << k for k in admissible)
            before = before_sums(worlds[admissible[0]], e, cuts)
            require(before[a] - before[b] >= DEMAND,
                    f"{label}: individual capacity did not rerank to a reversal {pair}")
            if requirement <= 0:
                erase_pairs.add(pair)
                witness = next((k for k, post in enumerate(world_scores)
                                if post[a] - post[b] + reserve >= DEMAND), None)
                require(witness is not None, f"{label}: no no-replacement rank world for {pair}")
                before = before_sums(worlds[witness], e)
                require(before[a] - before[b] >= DEMAND,
                        f"{label}: no-replacement ranks do not reverse {pair}")
                erase_events.append((e + 1, a + 1, b + 1))

        predictions = {}
        for first, second in combinations(needs, 2):
            lx, ly = needs[first], needs[second]
            a, b = first
            c, d = second
            key = a, b, c, d
            if compatible_separate[first] & compatible_separate[second]:
                coverage["same_world_separate"] += 1
            if any(x >= lx and y >= ly for x, y in states(first, second)):
                predictions[key] = (lx, ly)
            else:
                coverage["excluded_joint"] += 1
        supplied = set()
        for row in records(roster["witnesses"], label + " witnesses"):
            a, b, c, d, raw_cuts = records(row, label + " witness", 5)
            key = tuple(strict_int(x, 0, N_VISIBLE - 1, label + " endpoint") for x in (a, b, c, d))
            require(a < b and c < d and (a, b) < (c, d) and e not in key,
                    f"{label}: malformed witness endpoints {key}")
            require(key in predictions and key not in supplied, f"{label}: spurious or repeated witness {key}")
            cuts = tuple(strict_int(k, 0, t, label + " cut")
                         for k, t in zip(records(raw_cuts, label + " cuts", N_METRICS), tier_counts))
            x = sum(col[k] for col, k in zip(pair_shifts((a, b)), cuts))
            y = sum(col[k] for col, k in zip(pair_shifts((c, d)), cuts))
            chosen = next((k for k, post in enumerate(world_scores)
                           if post[a] - post[b] + losses[b] - losses[a] + x >= DEMAND
                           and post[c] - post[d] + losses[d] - losses[c] + y >= DEMAND), None)
            require(chosen is not None, f"{label}: witness {key} has no feasible full order")
            before = before_sums(worlds[chosen], e, cuts)
            post = world_scores[chosen]
            require(before[a] - before[b] >= DEMAND and before[c] - before[d] >= DEMAND
                    and post[a] < post[b] and post[c] < post[d],
                    f"{label}: explicit replacement and restoration do not reverse {key}")
            supplied.add(key)
        require(supplied == predictions.keys(), f"{label}: missing common-position events")
        len_erase = len(erase_pairs)
        if len_erase >= 2:
            for (a, b), (c, d) in combinations(erase_pairs, 2):
                witness = next((k for k, post in enumerate(world_scores)
                                if post[a]-post[b] + losses[b]-losses[a] >= DEMAND
                                and post[c]-post[d] + losses[d]-losses[c] >= DEMAND), None)
                require(witness is not None, f"{label}: unverified no-replacement joint reversal")
                before = before_sums(worlds[witness], e)
                require(before[a]-before[b] >= DEMAND and before[c]-before[d] >= DEMAND,
                        f"{label}: no-replacement joint reversal did not rerank")
        coverage["no_replacement_joint"] += len_erase * (len_erase - 1) // 2
        count = len(needs)
        stats = dict(entrant=e, erase_only=len_erase, potential=count,
                     separate=count * (count - 1) // 2, common=len(supplied))
        check_roster_stats(roster, stats, label)
        del stats["entrant"]
        statistics.update(stats)
        statistics["active_rosters"] += bool(supplied)
        statistics["max_common"] = max(statistics["max_common"], len(supplied))
    check_roster_stats(record["summary"], statistics, mode + " aggregate")
    require(coverage["excluded_joint"] + statistics["common"] == statistics["separate"],
            f"{mode}: incomplete joint event partition")
    require(statistics["common"] == {"zero": 6871, "last": 6679}[mode],
            f"{mode}: discrepancy with the reported result")
    print(f"{mode}: {len(worlds)} verified 50-row worlds, "
          f"{statistics['potential']} possible individual reversals, "
          f"{statistics['separate']} separately eligible joint events, "
          f"{statistics['common']} common positives reranked, {coverage['excluded_joint']} impossible")
    print(f"{mode}: {coverage['same_world_separate']}/{statistics['separate']} separately "
          f"eligible events have a recorded common full-roster world for two independent positions")
    print(f"{mode}: active restored teams {statistics['active_rosters']}, "
          f"largest common graph {statistics['max_common']}; no replacement "
          f"{statistics['erase_only']} individual, {coverage['no_replacement_joint']} joint")
    print(f"{mode}: no-replacement individual events (restored, after winner, before winner; "
          f"one-based public places) {erase_events}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--board", type=Path)
    args = parser.parse_args()
    board = args.board or args.screen.parent / "public_board/arc_vcc_2025_generalist_published_25.csv"
    try:
        check_boundary(args.screen / "boundary.json")
        for mode in ("zero", "last"):
            verify(mode, args.screen, board)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")


if __name__ == "__main__":
    main()

