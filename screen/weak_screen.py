#!/usr/bin/env python3
"""Find and verify 49-to-50 rank-world witnesses under weak public ordering."""

import argparse
from csv import DictReader
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path


METRICS = ("DES", "PDS", "MAE", "spearman_deg", "spearman_lfc", "AUPRC", "pearson_delta")
BOARD = "arc_vcc_2025_generalist_published_25.csv"
VISIBLE = 25
FULL = 50


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_board(public, mode):
    with (public / BOARD).open(encoding="utf-8-sig", newline="") as stream:
        reader = DictReader(stream)
        require(tuple(reader.fieldnames) == ("team", "official_placement", *METRICS), "Board fields differ")
        rows = list(reader)
    require([int(row["official_placement"]) for row in rows] == list(range(1, VISIBLE + 1)), "Visible rows differ")
    return [tuple(oriented(row[key], key, mode) for key in METRICS) for row in rows]


def oriented(score, metric, mode):
    if not score and mode == "last":
        return (1, Fraction(0))
    exact = Fraction(score or "0")
    return (0, exact if metric == "MAE" else -exact)


def final_input(public, mode, board):
    with (public / "final50.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = DictReader(stream)
        require(tuple(reader.fieldnames) == ("final_position", "shown", *METRICS[:3]), "Final fields differ")
        rows = list(reader)
    require([int(row["final_position"]) for row in rows] == list(range(1, FULL + 1)), "Final rows differ")
    shown = [int(row["shown"]) for row in rows if int(row["shown"])]
    require(sorted(shown) == list(range(1, VISIBLE + 1)), "Final revealed mapping differs")
    hidden = [tuple(oriented(row[key], key, mode) for key in METRICS[:3]) for row in rows if row["shown"] == "0"]
    require(len(hidden) == FULL - VISIBLE, "Final hidden rows differ")
    return [row[:3] for row in board] + hidden


def ranks(rows):
    return [tuple(1 + sum(other[k] < item[k] for other in rows) for k in range(len(item))) for item in rows]


def visible_tiers(column):
    order = {score: tier for tier, score in enumerate(sorted(set(column)))}
    return tuple(order[score] for score in column)


def input_hashes(public, proxy):
    names = [BOARD] + (["final50.csv"] if proxy else [])
    return {name: sha256((public / name).read_bytes()).hexdigest() for name in names}


def check_record(record, public):
    mode, proxy = record["missing"], record["fixed_final_columns"]
    require(mode in ("zero", "last") and type(proxy) is bool, "Unknown model")
    require(record["input_sha256"] == input_hashes(public, proxy), "Input digest differs")
    board = read_board(public, mode)
    full = [tuple(row) for row in record["full_rank_world"]]
    require(len(full) == FULL and all(len(row) == len(METRICS) for row in full), "Wrong full world shape")
    require(all(type(value) is int and 1 <= value <= FULL for row in full for value in row), "Invalid full rank")
    require(ranks(full) == full, "A column is not labelled by competition ranks")
    require([visible_tiers(col) for col in zip(*full[:VISIBLE])] ==
            [visible_tiers(col) for col in zip(*board)], "A visible metric order or tie differs")
    if proxy:
        require([row[:3] for row in full] == ranks(final_input(public, mode, board)), "Fixed proxy columns differ")
    after = [sum(row) for row in full]
    require(all(a <= b for a, b in zip(after[:VISIBLE - 1], after[1:VISIBLE])), "Visible order differs")
    require(after[VISIBLE - 1] < min(after[VISIBLE:]), "An unshown row ties or precedes the displayed cutoff")
    e = record["restored_public_position"] - 1
    require(0 <= e < VISIBLE, "Invalid restored row")
    reranked = [sum(row) for row in ranks(full[:e] + full[e + 1:])]
    before = reranked[:e] + [None] + reranked[e:]
    observed = []
    for pair in record["pairs"]:
        a, b = (k - 1 for k in pair)
        require(0 <= a < b < VISIBLE and e not in (a, b), "Invalid pair")
        before_margin, after_margin = before[a] - before[b], after[b] - after[a]
        require(before_margin >= 2 and after_margin >= 1, "Both strict margins are required")
        observed.append(dict(before_49=[before[a], before[b]], after_50=[after[a], after[b]],
                             before_margin=before_margin, after_margin=after_margin))
    require(len(observed) == 2 and record["pairs"][0] != record["pairs"][1], "Two distinct pairs required")
    require(record["margins"] == observed, "Stored margins differ")
    require(record["visible_rank_sums"] == after[:VISIBLE], "Stored displayed rank sums differ")
    require(record["min_hidden_rank_sum"] == min(after[VISIBLE:]), "Stored hidden minimum differs")
    ties = [i + 1 for i, (a, b) in enumerate(zip(after[:VISIBLE - 1], after[1:VISIBLE])) if a == b]
    require(record["tied_adjacent_positions"] == ties, "Stored displayed tie positions differ")
    return (mode, proxy, e + 1, record["pairs"], observed, ties)


def screen_candidates(board):
    candidates = []
    for e, row in enumerate(board):
        losses = [sum(u < v for u, v in zip(row, other)) for other in board]
        pairs = [(a, b, losses[b] - losses[a] - 2) for a, b in combinations(range(VISIBLE), 2)
                 if e not in (a, b) and losses[b] - losses[a] >= 3]
        for p, q in combinations(pairs, 2):
            a, b, cap_x = p
            c, d, cap_y = q
            # Each gap of k public positions with capacity c requires >= k-c ties.
            # A tie can serve both gaps only in the intersection of their boundaries.
            overlap = max(0, min(b, d) - max(a, c))
            ties_x, ties_y = max(0, b - a - cap_x), max(0, d - c - cap_y)
            minimum_ties = ties_x + ties_y - min(overlap, ties_x, ties_y)
            priority = (minimum_ties, len({a, b, c, d}) < 4, max(b, d) - min(a, c),
                        (b - a) + (d - c), -min(cap_x, cap_y))
            candidates.append((priority, e, p, q))
    return sorted(candidates)


def narrow_tie_screen(board):
    """Enumerate every necessary joint event under zero or one adjacent tie."""
    exact = {0: set(), 1: set()}
    for _, e, (a, b, cap_x), (c, d, cap_y) in screen_candidates(board):
        for tie in (None, *range(VISIBLE - 1)):
            x = b - a - int(tie is not None and a <= tie < b)
            y = d - c - int(tie is not None and c <= tie < d)
            if 1 <= x <= cap_x and 1 <= y <= cap_y:
                exact[int(tie is not None)].add(
                    (e + 1, a + 1, b + 1, c + 1, d + 1, tie + 1 if tie is not None else None)
                )
    return exact


def find_world(public, mode, proxy, max_ties, disjoint):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    board = read_board(public, mode)
    first_free = 3 if proxy else 0
    existing_ranks = ranks(board)
    fixed = ranks(final_input(public, mode, board)) if proxy else [()] * FULL
    score_offset = np.array([sum(fixed[i]) + sum(existing_ranks[i][first_free:]) for i in range(VISIBLE)])
    tiers = [visible_tiers(col) for col in zip(*board)]
    cut_vectors, column_membership, slots = [], [], []
    for metric in range(first_free, len(METRICS)):
        for cut in range(max(tiers[metric]) + 2):
            cut_vectors.append([int(tier >= cut) for tier in tiers[metric]])
            column_membership.append([int(metric == which) for which in range(first_free, len(METRICS))])
            slots.append((metric, cut))
    effect = np.asarray(cut_vectors, dtype=int).T
    totals = np.asarray(column_membership, dtype=int).T
    order = np.diff(np.eye(VISIBLE, dtype=int), axis=0)
    # Prioritize fewer public ties, then a lower displayed cutoff score.
    objective = np.r_[0.0001 * effect[-1] + 0.00000001 * effect.sum(axis=0), np.ones(VISIBLE - 1)]
    candidates = screen_candidates(board)
    indicators = np.eye(VISIBLE - 1, dtype=int)
    binary_order = np.vstack([indicators, np.zeros((2, VISIBLE - 1), dtype=int)])
    match_totals = np.c_[totals, np.zeros((len(totals), VISIBLE - 1), dtype=int)]
    tie_budget = np.r_[np.zeros(len(slots), dtype=int), np.ones(VISIBLE - 1, dtype=int)]
    for priority, e, p, q in candidates:
        if max_ties is not None and priority[0] > max_ties:
            break
        if disjoint and priority[1]:
            continue
        a, b, cap_x = p
        c, d, cap_y = q
        target = np.ones(VISIBLE + 1, dtype=int)
        cap = np.array([*[np.inf] * (VISIBLE - 1), cap_x, cap_y])
        transform = np.vstack([order, np.eye(VISIBLE, dtype=int)[b] - np.eye(VISIBLE, dtype=int)[a],
                                np.eye(VISIBLE, dtype=int)[d] - np.eye(VISIBLE, dtype=int)[c]])
        offset = transform @ score_offset
        constraints = [
            LinearConstraint(np.c_[transform @ effect, binary_order], target - offset, cap - offset),
            LinearConstraint(match_totals, FULL - VISIBLE, FULL - VISIBLE),
        ]
        if max_ties is not None:
            constraints.append(LinearConstraint(tie_budget, 0, max_ties))
        upper = np.r_[np.full(len(slots), FULL - VISIBLE), np.ones(VISIBLE - 1)]
        result = milp(objective, integrality=1, bounds=Bounds(0, upper), constraints=constraints,
                      options={"time_limit": 3})
        if result.x is None:
            continue
        count = np.rint(result.x[:len(slots)]).astype(int)
        differences = transform @ (score_offset + effect @ count)
        if (differences < 0).any() or (differences[-2:] < 1).any() or (differences > cap).any():
            continue
        if not (totals @ count == FULL - VISIBLE).all():
            continue
        ties = [i + 1 for i, d in enumerate(differences[:-2]) if d == 0]
        if max_ties is not None and len(ties) > max_ties:
            continue
        world = [list(row) for row in fixed]
        for metric in range(first_free, len(METRICS)):
            public_rank = [0] * VISIBLE
            hidden_ranks = []
            rank = 1
            for j, (column, cut) in enumerate(slots):
                if column != metric:
                    continue
                hidden_ranks.extend(range(rank, rank + int(count[j])))
                rank += int(count[j])
                same = [i for i, tier in enumerate(tiers[metric]) if tier == cut]
                for i in same:
                    public_rank[i] = rank
                rank += len(same)
            require(rank == FULL + 1, "Wrong rank count in completion")
            hidden_order = sorted(range(VISIBLE, FULL), key=lambda i: (-sum(world[i]), i))
            for i, assigned in enumerate(public_rank):
                world[i].append(assigned)
            for i, assigned in zip(hidden_order, hidden_ranks):
                world[i].append(assigned)
        after = [sum(row) for row in world]
        if min(after[VISIBLE:]) <= after[VISIBLE - 1]:
            continue
        survivors = [sum(row) for row in ranks(world[:e] + world[e + 1:])]
        before = survivors[:e] + [None] + survivors[e:]
        pairs = [[a + 1, b + 1], [c + 1, d + 1]]
        margins = [dict(before_49=[before[i], before[j]], after_50=[after[i], after[j]],
                        before_margin=before[i] - before[j], after_margin=after[j] - after[i])
                   for i, j in ((a, b), (c, d))]
        record = dict(missing=mode, fixed_final_columns=proxy, input_sha256=input_hashes(public, proxy),
                      restored_public_position=e + 1, pairs=pairs, margins=margins,
                      visible_rank_sums=after[:VISIBLE], min_hidden_rank_sum=min(after[VISIBLE:]),
                      tied_adjacent_positions=ties, full_rank_world=world)
        check_record(record, public)
        return record
    raise ValueError(f"No witness found for {mode}, fixed={proxy}; search does not prove infeasibility")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-board", type=Path, required=True)
    parser.add_argument("--certificate", type=Path, default=Path(__file__).with_name("witnesses.json"))
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--max-ties", type=int)
    parser.add_argument("--disjoint", action="store_true")
    parser.add_argument("--model", choices=("all", "unknown", "proxy"), default="all")
    opts = parser.parse_args()
    if opts.generate:
        records = []
        for proxy in (False, True):
            if opts.model != "all" and (opts.model == "proxy") != proxy:
                continue
            for mode in ("zero", "last"):
                record = find_world(opts.public_board, mode, proxy, opts.max_ties, opts.disjoint)
                records.append(record)
                print(check_record(record, opts.public_board), flush=True)
                opts.certificate.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    else:
        records = json.loads(opts.certificate.read_text(encoding="utf-8"))
        for record in records:
            print(check_record(record, opts.public_board))
            if opts.disjoint:
                require(len({i for pair in record["pairs"] for i in pair}) == 4, "Endpoints overlap")
            if opts.max_ties is not None:
                require(len(record["tied_adjacent_positions"]) <= opts.max_ties, "Too many ties")
        expected = {(mode, proxy) for mode in ("zero", "last") for proxy in (False, True)
                    if opts.model == "all" or (opts.model == "proxy") == proxy}
        require({(r["missing"], r["fixed_final_columns"]) for r in records} == expected
                and len(records) == len(expected), "Expected different models")
        for mode in ("zero", "last"):
            screened = narrow_tie_screen(read_board(opts.public_board, mode))
            require(not screened[0], "The strict-order control leaves joint candidates")
            require(screened[1] == {(2, 18, 20, 19, 20, 18)}, "Unexpected one-tie candidate set")
            print(f"{mode}: zero strict-order candidates and one one-tie candidate", sorted(screened[1]))


if __name__ == "__main__":
    main()
