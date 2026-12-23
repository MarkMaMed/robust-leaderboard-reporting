"""Audit exact overlapping ranks and interval-sensitive proxy placements."""

from argparse import ArgumentParser
from collections import Counter
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import io
import json
from pathlib import Path

PINS = {
    "public_board/arc_vcc_2025_generalist_published_25.csv":
        "f1639bf3411f06f226c766712096456269f9190aae773467f3691ff15ade752c",
    "public_board/final50.csv":
        "fb149fc519704ead5bf40691feb4a09d4b86fd93fc291ae8e9dc7f1bc8323f05",
    "screen/boundary.json":
        "af1518685909bd95abb8b29797e17bd001b9310ed87bede6c9ea70f6e6ab0ece",
}
GENERALIST, FINAL, BOUNDARY = PINS
SIGNS = {"DES": -1, "PDS": -1, "MAE": 1}
MULTIPLES = (1, 2, 5, 10)


def read_csv(text):
    return list(csv.DictReader(io.StringIO(text, newline="")))


def read_inputs(bundle):
    texts = {}
    for path, expected in PINS.items():
        content = (bundle / path).read_bytes()
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"Unexpected input hash for {path}")
        texts[path] = content.decode("utf-8")
    general = read_csv(texts[GENERALIST])
    final = read_csv(texts[FINAL])
    boundary = json.loads(texts[BOUNDARY])
    if [int(row["official_placement"]) for row in general] != list(range(1, 26)):
        raise ValueError("Unexpected Generalist placement sequence")
    if [int(row["final_position"]) for row in final] != list(range(1, 51)):
        raise ValueError("Unexpected Final placement sequence")
    visible = {int(row["shown"]): row for row in final if int(row["shown"])}
    hidden = {int(row["final_position"]): row for row in final if not int(row["shown"])}
    if len(hidden) != 25 or set(visible) != set(range(1, 26)):
        raise ValueError("Unexpected overlap or hidden roster size")
    positions = [int(visible[i]["final_position"]) for i in range(1, 26)]
    if positions != boundary["visible_final_positions"]:
        raise ValueError("Visible team mapping contradicts the pinned cutoff")
    if not all(Fraction(a) > Fraction(b) for a, b in zip(boundary["cutoff_scores"], boundary["cutoff_scores"][1:])):
        raise ValueError("Final cutoff does not order positions #50 through #52")
    return general, visible, hidden, boundary


def sign(a, b):
    return (a > b) - (a < b)


def concordance(first, second):
    counts = Counter({
        "strict_same": 0, "tie_both": 0, "strict_reversal": 0,
        "generalist_tie_only": 0, "final_tie_only": 0,
    })
    for i, j in combinations(range(len(first)), 2):
        left = sign(first[i], first[j])
        right = sign(second[i], second[j])
        if left == right:
            counts["strict_same" if left else "tie_both"] += 1
        elif left and right:
            counts["strict_reversal"] += 1
        else:
            counts["final_tie_only" if left else "generalist_tie_only"] += 1
    if sum(counts.values()) != 300:
        raise ValueError("Expected 300 distinct pairs of overlapping teams")
    return dict(counts, same=counts["strict_same"] + counts["tie_both"])


def relation(value, visible):
    return sum(score < value for score in visible), sum(score == value for score in visible)


def tiers(visible):
    by_value = {}
    for place, value in enumerate(visible, 1):
        by_value.setdefault(value, []).append(place)
    return sorted(by_value.items())


def possible_cuts(lo, hi, visible, ordered):
    cuts = []
    predecessor = None
    better = 0
    for level, positions in ordered:
        if (predecessor is None or predecessor < hi) and lo < level:
            cuts.append((better, 0))
        if lo <= level <= hi:
            cuts.append((better, len(positions)))
        better += len(positions)
        predecessor = level
    if predecessor < hi:
        cuts.append((better, 0))

    # Verify the list by evaluating every threshold and one point in every
    # open component of the uncertainty interval cut by the visible levels.
    probes = sorted({lo, hi, *(level for level, _ in ordered if lo <= level <= hi)})
    sample = probes + [(a + b) / 2 for a, b in zip(probes, probes[1:])]
    if set(cuts) != {relation(probe, visible) for probe in sample}:
        raise ValueError("Interval and probe calculations disagree")
    return cuts


def neighbors(value, ordered, polarity):
    better = [(level, indices) for level, indices in ordered if level < value]
    tied = [(level, indices) for level, indices in ordered if level == value]
    worse = [(level, indices) for level, indices in ordered if level > value]

    def format_tier(item):
        level, indices = item
        return {
            "Generalist_places": indices, "raw_score": str(level * polarity),
            "absolute_gap": str(abs(level - value)),
        }

    return {
        "better": format_tier(better[-1]) if better else None,
        "tied": format_tier(tied[0]) if tied else None,
        "worse": format_tier(worse[0]) if worse else None,
    }


def column(metric, index, general, overlap, hidden, boundary):
    polarity = SIGNS[metric]
    visible = [polarity * Fraction(row[metric]) for row in general]
    matched = [polarity * Fraction(overlap[i][metric]) for i in range(1, 26)]
    maximum = max(abs(a - b) for a, b in zip(visible, matched))
    maximizers = [i for i, (a, b) in enumerate(zip(visible, matched), 1) if abs(a - b) == maximum]
    ordered = tiers(visible)
    incoming = polarity * Fraction(boundary["boundary_scores"][index])
    drops = {pos: polarity * Fraction(row[metric]) for pos, row in hidden.items()}
    drops[51] = incoming
    rows = {}
    for pos, value in drops.items():
        cases = {}
        for multiple in MULTIPLES:
            lo, hi = value - multiple * maximum, value + multiple * maximum
            cuts = possible_cuts(lo, hi, visible, ordered)
            cases[str(multiple)] = {
                "possible": cuts,
                "raw_interval": sorted((str(lo * polarity), str(hi * polarity)), key=Fraction),
                "crossed_tiers": [
                    {"Generalist_places": positions, "raw_score": str(level * polarity)}
                    for level, positions in ordered if lo <= level <= hi
                ],
            }
        rows[pos] = {
            "Final_place": pos, "proxy_score": str(value * polarity),
            "nominal_cut": relation(value, visible), "scenarios": cases,
        }
    radius = min(abs(incoming - level) for level, _ in ordered)
    fixed = {}
    for multiple in MULTIPLES:
        uncertain = [
            pos for pos in hidden if len(rows[pos]["scenarios"][str(multiple)]["possible"]) > 1
        ]
        fixed[str(multiple)] = {"fixed": len(hidden) - len(uncertain), "ambiguous_Final_places": uncertain}
    return {
        "pair_agreement": concordance(visible, matched), "max_drift": str(maximum),
        "max_drift_Generalist_places": maximizers, "n_distinct_visible_tiers": len(ordered),
        "hidden_summary": fixed, "rows": rows, "incoming_raw_radius": str(radius),
        "incoming_scaled_radius": str(radius / maximum) if maximum else None,
        "incoming_neighbors": neighbors(incoming, ordered, polarity),
    }


def write_table(path, result):
    fields = (
        "metric", "Final_place", "scope", "drift_multiplier", "proxy_score", "lower_score",
        "upper_score", "nominal_better", "nominal_tied", "possible_cuts", "fixed",
        "min_better", "max_better", "crossed_tiers_Generalist_places", "crossed_tiers_scores",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for metric, report in result.items():
            for row in report["rows"].values():
                pos = row["Final_place"]
                better, tied = row["nominal_cut"]
                for multiplier, scenario in row["scenarios"].items():
                    cuts = scenario["possible"]
                    lo, hi = scenario["raw_interval"]
                    tiers_hit = scenario["crossed_tiers"]
                    writer.writerow(dict(
                        metric=metric, Final_place=pos, scope="incoming" if pos == 51 else "hidden",
                        drift_multiplier=multiplier, proxy_score=row["proxy_score"], lower_score=lo,
                        upper_score=hi, nominal_better=better, nominal_tied=tied,
                        possible_cuts=" ".join(f"{before}/{tied}" for before, tied in cuts),
                        fixed=len(cuts) == 1, min_better=cuts[0][0], max_better=cuts[-1][0],
                        crossed_tiers_Generalist_places=" ".join(
                            "/".join(map(str, tier["Generalist_places"])) for tier in tiers_hit
                        ),
                        crossed_tiers_scores=" ".join(tier["raw_score"] for tier in tiers_hit),
                    ))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    datasets = read_inputs(args.bundle)
    data = {metric: column(metric, i, *datasets) for i, metric in enumerate(SIGNS)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "audit.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    write_table(args.output / "cuts.csv", data)
    for metric, report in data.items():
        print(metric, "agreement", report["pair_agreement"], "max drift", report["max_drift"])
        for multiple in MULTIPLES:
            tag = str(multiple)
            hidden = report["hidden_summary"][tag]
            incoming = report["rows"][51]["scenarios"][tag]["possible"]
            print("  ", multiple, "fixed", hidden["fixed"], "ambiguous", hidden["ambiguous_Final_places"],
                  "incoming", incoming)
        print("   #51 nominal", report["rows"][51]["nominal_cut"],
              "normalized radius", report["incoming_scaled_radius"],
              "raw radius", report["incoming_raw_radius"])
        print("   #51 neighbors", report["incoming_neighbors"])


if __name__ == "__main__":
    main()

