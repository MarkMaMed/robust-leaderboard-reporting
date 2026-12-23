"""Build an offline certificate browser from precomputed policy JSON files."""

from argparse import ArgumentParser
from decimal import Decimal
from fractions import Fraction
from functools import reduce
import json
from math import gcd
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parent
THRESHOLD = Fraction(1, 4)
VIEWS = {
    "cellular_iid_100": ("Context IID · Top 100", 152, 85),
    "cellular_iid_5000": ("Context IID · Top 5,000", 150, 75),
    "cellular_ood_100": ("Context OOD · Top 100", 171, 89),
    "cellular_ood_5000": ("Context OOD · Top 5,000", 150, 79),
    "chemical_combo_100": ("Chemical pair · Top 100 (development)", 26, 21),
    "chemical_combo_5000": ("Chemical pair · Top 5,000", 22, 21),
    "chemical_single_100": ("Chemical single · Top 100", 64, 33),
    "chemical_single_5000": ("Chemical single · Top 5,000", 58, 37),
    "genetic_combo_100": ("Genetic pair · Top 100", 166, 107),
    "genetic_combo_5000": ("Genetic pair · Top 5,000", 142, 91),
    "genetic_single_100": ("Genetic single · Top 100", 149, 111),
    "genetic_single_5000": ("Genetic single · Top 5,000", 130, 105),
    "ae_adamson": ("Adamson", 18, 18),
    "ae_norman_from_scfoundation": ("Norman", 19, 19),
    "ae_replogle_k562_essential": ("Replogle K562", 19, 19),
    "ae_replogle_rpe1_essential": ("Replogle RPE1", 20, 20),
}


def require(condition, location, explanation):
    if not condition:
        raise ValueError(f"{location}: {explanation}")


def unique_strings(items):
    return (isinstance(items, list) and items
            and all(isinstance(item, str) and item for item in items)
            and len(set(items)) == len(items))


def exact_and_decimal(value):
    decimal = Decimal(value.numerator) / Decimal(value.denominator)
    display = f"{decimal:.6f}"
    if value != 0 and Decimal(display) == 0:
        display = f"{decimal:.5E}"
    return {"exact": str(value), "decimal": display, "number": float(value)}


def check_claim(raw, names, metrics, chosen, view_key):
    a, b = raw["a"], raw["b"]
    where = f"{view_key}, {a} over {b}"
    n = raw["cases"]
    sums = raw["lead_sums"]
    weight_parts = raw["min_weights"]
    roster = raw["min_roster"]

    require(a != b and {a, b} <= names, where, "unknown or repeated endpoint")
    require(type(n) is int and n > 0, where, "invalid case count")
    require(len(sums) == metrics and all(type(s) is int for s in sums),
            where, "invalid original lead vector")
    require(all(abs(s) <= n * (len(names) - 1) for s in sums),
            where, "original lead outside rank range")
    require(len(weight_parts) == metrics
            and all(type(p) is int and p >= 0 for p in weight_parts)
            and reduce(gcd, weight_parts) == 1,
            where, "invalid integer weights")
    require(unique_strings(roster) and chosen | {a, b} <= set(roster) <= names,
            where, "minimizing roster does not retain anchors and endpoints")

    scale = sum(weight_parts)
    weights = [Fraction(part, scale) for part in weight_parts]
    original_criteria = [Fraction(s, n) for s in sums]
    original = sum(w * gap for w, gap in zip(weights, original_criteria))
    require(max(original_criteria) >= THRESHOLD and original >= THRESHOLD,
            where, "ineligible direction or minimizing weights")
    active = [gap for w, gap in zip(weights, original_criteria) if w]
    is_boundary_vertex = (len(active) == 2 and min(active) < THRESHOLD < max(active)
                          and original == THRESHOLD)
    require(len(active) == 1 or is_boundary_vertex,
            where, "minimizing weights are not a clipped-simplex vertex")

    minimum = Fraction(raw["min_after"])
    require(type(raw["certified"]) is bool and raw["certified"] == (minimum > 0),
            where, "certificate status disagrees with exact sign")
    require(minimum <= original and abs(minimum) <= len(roster) - 1,
            where, "minimum outside the possible gap range")
    require((minimum * n * scale).denominator == 1,
            where, "minimum unattainable on the integer rank grid")
    withdrawals = len(names) - len(roster)
    require(abs(minimum - original) <= withdrawals,
            where, "gap change exceeds the number of withdrawals")
    return {
        "a": a,
        "b": b,
        "certified": raw["certified"],
        "minimum": exact_and_decimal(minimum),
        "original": exact_and_decimal(original),
        "original_criteria": [str(gap) for gap in original_criteria],
        "weights": [exact_and_decimal(weight) for weight in weights],
        "roster": roster,
    }


def load_view(path, key, metadata):
    label, eligible, protected = metadata
    raw = json.loads(path.read_text(encoding="utf-8"))
    require(unique_strings(raw["names"]) and unique_strings(raw["metrics"])
            and unique_strings(raw["chosen"]), key, "invalid roster, anchors, or metrics")
    names, chosen = set(raw["names"]), set(raw["chosen"])
    require(chosen <= names and len(chosen) == len(names) // 2,
            key, "invalid half-budget anchor roster")

    claims = []
    lead_vectors = {}
    for entry in raw["claims"]:
        claim = check_claim(entry, names, len(raw["metrics"]), chosen, key)
        pair = claim["a"], claim["b"]
        require(pair not in lead_vectors, key, f"duplicate direction {pair}")
        lead_vectors[pair] = entry["lead_sums"]
        claims.append(claim)
    require(len(claims) == eligible and sum(c["certified"] for c in claims) == protected,
            key, "coverage counts disagree with the precomputed policy")
    case_counts = {c["cases"] for c in raw["claims"]}
    require(len(case_counts) == 1, key, "case counts differ between directions")
    n = case_counts.pop()
    for (a, b), sums in lead_vectors.items():
        reverse = [-s for s in sums]
        require(((b, a) in lead_vectors) == (max(reverse) >= n * THRESHOLD),
                key, f"reverse eligibility mismatch for {a}, {b}")
        if (b, a) in lead_vectors:
            require(lead_vectors[b, a] == reverse,
                    key, f"opposite original leads disagree for {a}, {b}")

    return {
        "key": key,
        "label": label,
        "archive": "Ahlmann-Eltze et al." if key.startswith("ae_") else "scPerturBench",
        "source": path.name,
        "names": raw["names"],
        "chosen": raw["chosen"],
        "metrics": raw["metrics"],
        "cases": n,
        "protected": protected,
        "claims": claims,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DIRECTORY.parent / "results")
    parser.add_argument("--check", action="store_true", help="validate without writing HTML")
    args = parser.parse_args()

    views = [load_view(args.results / f"policy_{key}.json", key, metadata)
             for key, metadata in VIEWS.items()]
    claims = sum(len(view["claims"]) for view in views)
    protected = sum(view["protected"] for view in views)
    print(f"Validated {claims:,} directions in {len(views)} views "
          f"({protected:,} protected, {claims - protected:,} counterexamples).")

    if not args.check:
        data = json.dumps(views, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
        template = (DIRECTORY / "template.html").read_text(encoding="utf-8")
        require(template.count("__POLICY_DATA__") == 1, "template", "invalid data marker")
        target = DIRECTORY / "index.html"
        target.write_text(template.replace("__POLICY_DATA__", data), encoding="utf-8")
        print(f"Wrote {target} ({target.stat().st_size:,} bytes).")


if __name__ == "__main__":
    main()
