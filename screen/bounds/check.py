"""Verify interval-screen positive and negative certificates using exact arithmetic."""

from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
import io
from itertools import combinations
from hashlib import sha256
import json
from pathlib import Path

VISIBLE = HIDDEN = 25
FULL = VISIBLE + HIDDEN
MARGIN = 2
SCALES = (0, 1, 2, 5, 10)
METRICS = ("DES", "PDS", "MAE", "spearman_deg", "spearman_lfc", "AUPRC", "pearson_delta")
SIGNS = (-1, -1, 1, -1, -1, -1, -1)
PINS = {
    "public_board/arc_vcc_2025_generalist_published_25.csv":
        "f1639bf3411f06f226c766712096456269f9190aae773467f3691ff15ade752c",
    "public_board/final50.csv":
        "fb149fc519704ead5bf40691feb4a09d4b86fd93fc291ae8e9dc7f1bc8323f05",
    "screen/boundary.json":
        "af1518685909bd95abb8b29797e17bd001b9310ed87bede6c9ea70f6e6ab0ece",
}
FIELDS = {"mode", "scale", "zcuts", "candidates", "screen", "counts", "worlds", "rejected", "events"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def items(value, size, label):
    require(type(value) is list and (size is None or len(value) == size), f"{label}: wrong list shape")
    return value


def integer(value, lo, hi, label):
    require(type(value) is int and lo <= value <= hi, f"{label}: invalid integer")
    return value


def exact(value):
    require(type(value) is str, "Expected an exact score encoded as a string")
    return Fraction(value)


def json_unique(text):
    def pairs(entries):
        result = dict(entries)
        require(len(result) == len(entries), "Repeated JSON key")
        return result

    def invalid_number(_):
        raise ValueError("Unexpected real JSON number")
    return json.loads(text, object_pairs_hook=pairs, parse_float=invalid_number, parse_constant=invalid_number)


def json_file(path):
    return json_unique(path.read_text(encoding="utf-8"))


def raw_inputs(bundle):
    contents = []
    for path, expected in PINS.items():
        body = (bundle / path).read_bytes()
        require(sha256(body).hexdigest() == expected, f"Unexpected pinned input digest for {path}")
        contents.append(body.decode("utf-8"))
    public, final = (list(csv.DictReader(io.StringIO(text, newline=""))) for text in contents[:2])
    metadata = json_unique(contents[2])
    require([int(row["official_placement"]) for row in public] == list(range(1, VISIBLE + 1)),
            "Generalist roster order differs")
    require([int(row["final_position"]) for row in final] == list(range(1, FULL + 1)),
            "Final roster order differs")
    mapped = {int(row["shown"]): int(row["final_position"]) for row in final if int(row["shown"])}
    require(sorted(mapped) == list(range(1, VISIBLE + 1)), "Unexpected overlap IDs")
    require([mapped[i] for i in range(1, VISIBLE + 1)] == metadata["visible_final_positions"],
            "Final overlap disagrees with pinned metadata")
    cutoff = [exact(score) for score in metadata["cutoff_scores"]]
    require(len(cutoff) == 3 and cutoff[0] > cutoff[1] > cutoff[2], "Invalid Final cutoff")
    fixed = [tuple(exact(row[m]) * s for m, s in zip(METRICS[:3], SIGNS)) for row in final]
    hidden = [vals for vals, row in zip(fixed, final) if int(row["shown"]) == 0]
    require(len(hidden) == HIDDEN, "Unexpected hidden roster size")
    overlap = [fixed[mapped[i] - 1] for i in range(1, VISIBLE + 1)]
    boundary = tuple(exact(score) * s for score, s in zip(metadata["boundary_scores"], SIGNS))
    require(len(boundary) == 3, "Unexpected incoming score vector")
    return public, overlap, hidden, boundary


def visible_scores(public, mode):
    columns = []
    for metric, polarity in zip(METRICS, SIGNS):
        observed = [exact(row[metric]) * polarity for row in public if row[metric]]
        if metric in METRICS[:3]:
            require(len(observed) == VISIBLE, f"Missing score in fixed column {metric}")
        fill = max(observed, default=Fraction(0)) + 1 if mode == "last" else Fraction(0)
        columns.append(tuple(exact(row[metric]) * polarity if row[metric] else fill for row in public))
    return tuple(zip(*columns))


def ranks(rows):
    # Standard competition ranks, with tied rows sharing the first rank.
    by_metric = []
    for values in zip(*rows):
        ordered = sorted(values)
        by_metric.append(tuple(bisect_left(ordered, v) + 1 for v in values))
    return tuple(zip(*by_metric))


def caps(levels, lo, hi):
    # The count of distinct visible levels <= x is a step function. Every
    # intermediate count is attained because the visible levels are distinct.
    require(lo <= hi, "Reversed score interval")
    return tuple(range(bisect_right(levels, lo), bisect_right(levels, hi) + 1))


def score_at_cut(levels, lo, hi, cut):
    score = max(lo, levels[cut - 1]) if cut else lo
    require(lo <= score <= hi and bisect_right(levels, score) == cut,
            "Incoming cut cannot be realized by a score in the interval")
    return score


def endpoints(values, label):
    a, b, c, d = (integer(i, 0, VISIBLE - 1, label) for i in values)
    require(a < b and c < d and (a, b) < (c, d), f"{label}: endpoint order differs")
    return a, b, c, d


@dataclass(frozen=True)
class World:
    scores: tuple
    sums: tuple


def inspect_world(raw, visible, hidden, radius, visible_ranks, label):
    matrix, original = items(raw, 2, label)
    stored = tuple(tuple(integer(v, 1, FULL, label) for v in items(row, 7, label))
                   for row in items(matrix, FULL, label))
    values = [tuple(map(exact, items(row, 3, label))) for row in items(original, HIDDEN, label)]
    for row, center in zip(values, hidden):
        require(all(abs(v - m) <= r for v, m, r in zip(row, center, radius)),
                f"{label}: hidden score outside its row-specific legal interval")
    prefix = [v[:3] for v in visible] + values
    scores = tuple(fixed + tuple(2 * r for r in line[3:]) for fixed, line in zip(prefix, stored))
    require(ranks(scores) == stored, f"{label}: seven-column rerank disagrees with stored world")
    require(ranks(scores[:VISIBLE]) == visible_ranks,
            f"{label}: displayed tiers differ from public weak orders")
    sums = tuple(map(sum, stored))
    require(all(a < b for a, b in zip(sums[:VISIBLE], sums[1:VISIBLE])),
            f"{label}: displayed sum order is not strict")
    require(sums[VISIBLE - 1] < min(sums[VISIBLE:]), f"{label}: a hidden row enters the displayed prefix")
    return World(scores, sums)


def exclusion_weight(key, multipliers):
    a, b, c, d, x, y = key
    weights = [0] * VISIBLE
    for i, multiplier in enumerate(multipliers[:-2]):
        weights[i] -= multiplier
        weights[i + 1] += multiplier
    weights[a] += multipliers[-2]
    weights[b] -= multipliers[-2]
    weights[c] += multipliers[-1]
    weights[d] -= multipliers[-1]
    constant = -sum(multipliers[:-2]) + multipliers[-2] * x + multipliers[-1] * y
    return weights, constant


def check_exclusion(key, multipliers, ranks0, tier_positions, hidden_cuts, label):
    weights, constant = exclusion_weight(key, multipliers)
    bound = constant + sum(w * rank for w, rank in zip(weights, ranks0))
    for j, column_tiers in enumerate(tier_positions):
        grouped = [0] * (1 + max(column_tiers))
        for tier, weight in zip(column_tiers, weights):
            grouped[tier] += weight
        suffix = [0] + [0] * len(grouped)
        for k in reversed(range(len(grouped))):
            suffix[k] = suffix[k + 1] + grouped[k]
        if j < 3:
            bound += sum(max(suffix[k] for k in allowed) for allowed in hidden_cuts[j])
        else:
            bound += HIDDEN * max(suffix)
    require(bound < 0, f"{label}: nonnegative exclusion bound ({bound})")


def check_event(raw, worlds, level_counts, incoming_cuts, cut_scores, label):
    e, a, b, c, d, cuts, world_id = items(raw, 7, label)
    event = integer(e, 0, VISIBLE - 1, label), *endpoints((a, b, c, d), label)
    require(event[0] not in event[1:], f"{label}: a reversal endpoint is removed")
    world = worlds[integer(world_id, 0, len(worlds) - 1, label)]
    cuts = tuple(integer(k, 0, cap, label)
                 for k, cap in zip(items(cuts, 7, label), level_counts))
    fixed_scores = []
    for j, cut in enumerate(cuts[:3]):
        require(cut in incoming_cuts[j], f"{label}: illegal #51 cut in fixed column {j}")
        fixed_scores.append(cut_scores[j][cut])
    free_scores = []
    for j, cut in enumerate(cuts[3:], 3):
        ordered = sorted({row[j] for row in world.scores[:VISIBLE]})
        require(len(ordered) == level_counts[j], f"{label}: wrong number of free tiers")
        free_scores.append(ordered[cut] - 1 if cut < len(ordered) else ordered[-1] + 1)
    pending = tuple(fixed_scores + free_scores)
    survivors = tuple(i for i in range(FULL) if i != e)
    before_roster = tuple(world.scores[i] for i in survivors) + (pending,)
    before = dict(zip(survivors, map(sum, ranks(before_roster))))
    require(before[a] - before[b] >= MARGIN and before[c] - before[d] >= MARGIN,
            f"{label}: shared #51 row fails direct seven-column reversal replay")
    require(world.sums[a] < world.sums[b] and world.sums[c] < world.sums[d],
            f"{label}: restored world has no strict endpoint order")
    return event


def verify_one(path, inputs, mode, scale):
    public, overlap, hidden, center = inputs
    visible = visible_scores(public, mode)
    visible_ranks = ranks(visible)
    ranks0 = tuple(map(sum, visible_ranks))
    radius = tuple(scale * max(abs(v[j] - o[j]) for v, o in zip(visible, overlap)) for j in range(3))
    levels = tuple(tuple(sorted(set(col))) for col in zip(*visible))
    tier_positions = tuple(tuple(bisect_left(col, v) for v in values) for col, values in zip(levels, zip(*visible)))
    counts = tuple(map(len, levels))
    intervals = tuple((score - r, score + r) for score, r in zip(center, radius))
    incoming = tuple(caps(col, lo, hi) for col, (lo, hi) in zip(levels[:3], intervals))
    representatives = [
        {k: score_at_cut(col, lo, hi, k) for k in legal}
        for col, (lo, hi), legal in zip(levels[:3], intervals, incoming)
    ]
    hidden_cuts = tuple(
        tuple(caps(levels[j], row[j] - radius[j], row[j] + radius[j]) for row in hidden)
        for j in range(3)
    )

    record = json_file(path)
    require(isinstance(record, dict) and set(record) == FIELDS, f"{path.name}: unexpected result schema")
    require(record["mode"] == mode and integer(record["scale"], 0, 10, path.name) == scale,
            f"{path.name}: mode or scale differs")
    supplied_cuts = tuple(tuple(integer(i, 0, cap, path.name) for i in items(row, None, path.name))
                          for row, cap in zip(items(record["zcuts"], 3, path.name), counts))
    require(supplied_cuts == incoming, f"{path.name}: incoming cut lists differ")

    worlds = tuple(
        inspect_world(world, visible, hidden, radius, visible_ranks, f"{path.name} world {i}")
        for i, world in enumerate(items(record["worlds"], None, path.name))
    )
    positive = set()
    for i, row in enumerate(items(record["events"], None, path.name)):
        event = check_event(row, worlds, counts, incoming, representatives, f"{path.name} event {i}")
        require(event not in positive, f"{path.name}: duplicate positive {event}")
        positive.add(event)

    negative = defaultdict(set)
    for i, raw in enumerate(items(record["rejected"], None, path.name)):
        label = f"{path.name} exclusion {i}"
        key, weight = items(raw, 2, label)
        a, b, c, d, x, y = items(key, 6, label)
        direction = endpoints((a, b, c, d), label)
        pair = integer(x, b - a, 12, label), integer(y, d - c, 12, label)
        require(pair not in negative[direction], f"{label}: duplicate proof key")
        y_vector = tuple(integer(w, 0, 2**63 - 1, label) for w in items(weight, VISIBLE + 1, label))
        check_exclusion((*direction, *pair), y_vector, ranks0, tier_positions, hidden_cuts, label)
        negative[direction].add(pair)

    placements = (*incoming, *(tuple(range(cap + 1)) for cap in counts[3:]))
    increments = tuple(tuple(tuple(int(tier >= k) for tier in column) for k in legal)
                       for column, legal in zip(tier_positions, placements))
    pairs = tuple(combinations(range(VISIBLE), 2))

    @cache
    def effect(pair):
        a, b = pair
        return tuple(tuple(table[a] - table[b] for table in col) for col in increments)

    @cache
    def joint(first, second):
        reachable = {(0, 0)}
        for a, b in zip(effect(first), effect(second)):
            local = set(zip(a, b))
            reachable = {(p + x, q + y) for p, q in reachable for x, y in local}
        return reachable

    maximum = {pair: sum(map(max, effect(pair))) for pair in pairs}
    candidates = set()
    screened = set()
    reachable_proofs = set()
    used = set()
    for e in range(VISIBLE):
        deleted = [sum(a < b for a, b in zip(visible[e], row)) for row in visible]
        caps_after_delete = {
            (a, b): deleted[b] - deleted[a] - MARGIN for a, b in pairs if e not in (a, b)
        }
        live = [p for p, base in caps_after_delete.items() if base + maximum[p] >= p[1] - p[0]]
        for first, second in combinations(live, 2):
            direction = *first, *second
            event = e, *direction
            candidates.add(event)
            ax, ay = caps_after_delete[first], caps_after_delete[second]
            viable = [(ax + x, ay + y) for x, y in joint(first, second)
                      if ax + x >= first[1] - first[0] and ay + y >= second[1] - second[0]]
            if not viable:
                continue
            screened.add(event)
            proofs = negative.get(direction, set())
            for x, y in viable:
                if (x, y) in proofs:
                    reachable_proofs.add((*direction, x, y))
                if event not in positive:
                    dominator = next(((u, v) for u, v in sorted(proofs) if u >= x and v >= y), None)
                    require(dominator is not None,
                            f"{path.name}: missing exclusion for candidate {event} at {(x, y)}")
                    used.add((*direction, *dominator))
    require(positive <= screened, f"{path.name}: positive outside independently enumerated screen")
    require(len(reachable_proofs) == sum(map(len, negative.values())),
            f"{path.name}: exclusion certificate outside the enumerated eligible states")
    require(integer(record["candidates"], 0, len(candidates), f"{path.name} candidate count") == len(candidates),
            f"{path.name}: candidate count differs")
    require(integer(record["screen"], 0, len(screened), f"{path.name} screened count") == len(screened),
            f"{path.name}: jointly possible cut count differs")
    by_entrant = Counter(event[0] for event in positive)
    supplied_counts = [integer(value, 0, len(positive), path.name)
                       for value in items(record["counts"], VISIBLE, path.name)]
    require(supplied_counts == [by_entrant[e] for e in range(VISIBLE)], f"{path.name}: entrant counts differ")
    print(f"{mode} {scale}x: {len(candidates)} candidates, {len(screened)} screened, "
          f"{len(positive)} reranked positives, {len(worlds)} legal worlds, "
          f"{len(reachable_proofs)} valid exclusions ({len(used)} used)", flush=True)
    return candidates, screened, positive


def check_baselines(bundle, mode, results):
    zero_scale = json_file(bundle / "screen" / f"{mode}_proxy.json")
    known = {tuple(row[:5]) for row in zero_scale["events"]}
    require(results[0][2] == known, f"{mode}: zero scale differs from archived exact-input proxy")
    unbounded = json_file(bundle / "screen" / f"{mode}.json")
    expanded = {(row["entrant"], *event[:4]) for row in unbounded["rosters"] for event in row["witnesses"]}
    require(results[-1][2] <= expanded, f"{mode}: envelope result outside archived unknown-column screen")
    for small, large in zip(results, results[1:]):
        require(all(before <= after for before, after in zip(small, large)),
                f"{mode}: candidates, screen, or positives violate scale nesting")
    print(f"{mode}: exact proxy identity, unknown-column containment and all scale nestings verified")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    try:
        inputs = raw_inputs(args.bundle)
        for mode in ("zero", "last"):
            results = [verify_one(args.results / f"{mode}_{scale}.json", inputs, mode, scale)
                       for scale in SCALES]
            check_baselines(args.bundle, mode, results)
    except (ValueError, OSError, TypeError, KeyError, IndexError, ZeroDivisionError) as error:
        parser.exit(1, f"Verification failed: {error}\n")


if __name__ == "__main__":
    main()

