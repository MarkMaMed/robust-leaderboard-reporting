"""Exact Generalist screening audit with three fixed visible cuts for Final #51."""

import argparse
from collections import Counter
from csv import DictReader
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys


def by_place(path, field, ignore_zero=False):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(DictReader(stream))
    selected = [(int(row[field]), row) for row in rows if not ignore_zero or int(row[field])]
    result = dict(selected)
    assert len(result) == len(selected)
    return result


def source_evidence(board_dir, metadata):
    data = by_place(board_dir / "arc_vcc_2025_generalist_published_25.csv", "official_placement")
    final = by_place(board_dir / "final50.csv", "shown", ignore_zero=True)
    assert sorted(data) == sorted(final) == list(range(1, 26))
    assert [int(final[p]["final_position"]) for p in data] == metadata["visible_final_positions"]
    result = {}
    for name, raw in zip(("DES", "PDS", "MAE"), metadata["boundary_scores"]):
        direction = 1 if name == "MAE" else -1
        published = {p: direction * Fraction(row[name]) for p, row in data.items()}
        proxy = {p: direction * Fraction(row[name]) for p, row in final.items()}
        score = direction * Fraction(raw)
        for a, b in combinations(published, 2):
            assert (published[a] < published[b], published[a] > published[b]) == (
                proxy[a] < proxy[b], proxy[a] > proxy[b]
            ), (name, a, b)
        cut = sum(value <= score for value in set(published.values()))
        assert cut == sum(value <= score for value in set(proxy.values()))
        assert all(value != score for value in published.values())
        lower = max(value for value in published.values() if value < score)
        upper = min(value for value in published.values() if value > score)
        result[name] = dict(
            matched_relations=300, cut=cut,
            score_orientation="minimize" if direction == 1 else "maximize",
            final_score_51=str(Fraction(raw)),
            oriented_cut_interval=[str(lower), str(upper)],
            downside_margin=str(score - lower),
            upside_margin=str(upper - score),
            max_observed_absolute_drift=str(max(abs(published[i] - proxy[i]) for i in published)),
            numeric_differences=sum(published[i] != proxy[i] for i in published),
        )
    return result


def analyze(bundle, verifier, mode, fixed_cuts):
    screen = bundle / "screen"
    board = verifier.parse_board(bundle / "public_board/arc_vcc_2025_generalist_published_25.csv", mode)
    saved = verifier.strict_json(screen / f"{mode}.json")
    orders, worlds = verifier.check_worlds(saved["worlds"], board, mode)
    limits = tuple(max(col) + 1 for col in orders)
    fixed_domains = tuple((cut,) for cut in fixed_cuts)
    allowed = fixed_domains + tuple(range(n + 1) for n in limits[len(fixed_cuts):])
    all_pairs = tuple(combinations(range(25), 2))

    @cache
    def shifts(pair):
        a, b = pair
        return tuple(tuple(int(col[a] >= cut) - int(col[b] >= cut) for cut in domain)
                     for col, domain in zip(orders, allowed))

    def single_maximum(pair):
        contribution = shifts(pair)
        choice = tuple(max(range(len(v)), key=v.__getitem__) for v in contribution)
        return sum(v[i] for v, i in zip(contribution, choice)), tuple(
            domain[i] for domain, i in zip(allowed, choice)
        )

    @cache
    def joint(first, second):
        states = {(0, 0): ()}
        for x, y, domain in zip(shifts(first), shifts(second), allowed):
            local = {(a, b): cut for a, b, cut in zip(x, y, domain)}
            states = {(a + x, b + y): cuts + (cut,)
                      for (a, b), cuts in states.items() for (x, y), cut in local.items()}
        return states

    # The source certificates provide full restored worlds. Every positive
    # event below reranks one such world using the same #51 for both pairs.
    world_scores = [post for _, post, _ in worlds]
    certificates = []
    for e in range(25):
        deletion = [sum(col[e] < col[i] for col in orders) for i in range(25)]
        candidates = {}
        for a, b in all_pairs:
            if e in (a, b):
                continue
            gain = deletion[b] - deletion[a]
            required = 2 + (b - a) - gain
            value, cuts = single_maximum((a, b))
            if value < required:
                continue
            world_index = next(i for i, post in enumerate(world_scores)
                               if post[b] - post[a] == b - a)
            before = verifier.before_sums(worlds[world_index], e, cuts)
            assert before[a] - before[b] >= 2
            candidates[a, b] = required

        events = []
        for (a, b), (c, d) in combinations(candidates, 2):
            x, y = candidates[a, b], candidates[c, d]
            cuts = next((cuts for (p, q), cuts in joint((a, b), (c, d)).items()
                         if p >= x and q >= y), None)
            if cuts is None:
                continue
            world_index = next(i for i, post in enumerate(world_scores)
                               if post[b] - post[a] == b - a and post[d] - post[c] == d - c)
            post = world_scores[world_index]
            before = verifier.before_sums(worlds[world_index], e, cuts)
            margins = [before[a] - before[b], before[c] - before[d]]
            assert min(margins) >= 2 and post[a] < post[b] and post[c] < post[d]
            assert tuple(cuts[:len(fixed_cuts)]) == fixed_cuts
            events.append(dict(pairs=[[a+1, b+1], [c+1, d+1]], world=world_index,
                               cuts=cuts, before_margins=margins,
                               after_margins=[post[b] - post[a], post[d] - post[c]]))
        count = len(candidates)
        certificates.append(dict(restored_place=e+1, eligible_individual=count,
                                 eligible_joint=count*(count-1)//2,
                                 common_positives=len(events), events=events))

    stats = Counter()
    for roster in certificates:
        stats.update({field: roster[field] for field in
                      ("eligible_individual", "eligible_joint", "common_positives")})
        stats["active_restorations"] += bool(roster["common_positives"])
        stats["excluded_by_shared_cut"] += roster["eligible_joint"] - roster["common_positives"]
    stats["max_events_one_restoration"] = max(row["common_positives"] for row in certificates)
    return dict(mode=mode, restored_worlds_used=sorted({event["world"] for r in certificates for event in r["events"]}),
                summary=dict(stats), rosters=certificates)


def verify_containment(screen, mode, certificate, verifier):
    free_rows = verifier.strict_json(screen / f"{mode}.json")["rosters"]
    proxy_rows = verifier.strict_json(screen / f"{mode}_proxy.json")["events"]
    free = {(row["entrant"] + 1, *(x + 1 for x in event[:4]))
            for row in free_rows for event in row["witnesses"]}
    proxy = {tuple(x + 1 for x in event[:5]) for event in proxy_rows}
    cut = {(row["restored_place"], *(x for pair in event["pairs"] for x in pair))
           for row in certificate["rosters"] for event in row["events"]}
    assert len(free) == sum(row["common"] for row in free_rows)
    assert len(proxy) == len(proxy_rows)
    assert len(cut) == certificate["summary"]["common_positives"]
    assert proxy <= cut <= free
    return dict(all_free=len(free), only_incoming_cuts=len(cut), all_proxy=len(proxy),
                excluded_by_incoming_cuts=len(free - cut),
                additionally_excluded_by_hidden_proxy=len(cut - proxy))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path)
    target.add_argument("--verify", type=Path)
    args = parser.parse_args()
    # The established verifier supplies rank reconstruction and verifies
    # that the reused full worlds satisfy the Generalist public constraints.
    sys.path.insert(0, str(args.bundle / "screen"))
    import verify as verifier

    screen = args.bundle / "screen"
    verifier.check_boundary(screen / "boundary.json")
    metadata = verifier.strict_json(screen / "boundary.json")
    evidence = source_evidence(args.bundle / "public_board", metadata)
    fixed = tuple(row["cut"] for row in evidence.values())
    modes = {}
    for mode in ("zero", "last"):
        result = analyze(args.bundle, verifier, mode, fixed)
        result["containment"] = verify_containment(screen, mode, result, verifier)
        modes[mode] = result
    inputs = ("public_board/arc_vcc_2025_generalist_published_25.csv", "public_board/final50.csv",
              "screen/boundary.json", "screen/zero.json", "screen/last.json",
              "screen/zero_proxy.json", "screen/last_proxy.json")
    fingerprints = {name: sha256((args.bundle / name).read_bytes()).hexdigest() for name in inputs}
    certificate = dict(fixed_cuts=fixed, source_evidence=evidence, source_hashes=fingerprints, modes=modes)
    serialized = json.dumps(certificate, separators=(",", ":"), ensure_ascii=True) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(serialized)
    else:
        assert json.loads(serialized) == json.loads(args.verify.read_text(encoding="utf-8"))
        print("Certificate matches independent cut enumeration and direct reranking.")
    for mode, item in certificate["modes"].items():
        print(mode, item["summary"])


if __name__ == "__main__":
    main()
