"""Compare search and verification outputs row by row."""

import argparse
import csv
from pathlib import Path


def index(path, key_fields, value_fields):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {
        tuple(row[key] for key in key_fields): tuple(int(row[key]) for key in value_fields)
        for row in rows
    }
    assert len(indexed) == len(rows), f"Duplicate keys in {path}"
    return indexed


def compare_held(work):
    keys = ("view", "entrant", "policy")
    original = index(
        work / "secondary.csv", keys,
        ("length", "coverage", "optimal", "exposed", "equal_qual", "susceptible"),
    )
    independent = index(
        work / "independent" / "trials.csv", keys,
        ("length", "equal_secondary_score", "equal_optimal", "equal_exposed",
         "equal_qualified_vertices", "equal_vulnerable_vertices"),
    )
    assert original.keys() == independent.keys() and len(original) == 284
    for key, values in original.items():
        assert values == independent[key], (key, values, independent[key])


def compare_full(work, archive):
    counts = index(
        work / "coverage_counts.csv", ("view", "readers", "template"),
        ("length", "direct", "among_longest"),
    )
    certificates = index(
        archive / "full" / "views.csv", ("view", "reader_rule", "template_policy"),
        ("longest", "coverage_free", "coverage_at_length"),
    )
    rule = {"common": "per_reader", "across": "across_reader"}
    normalized = {
        (view, rule[readers], template): values
        for (view, readers, template), values in counts.items()
    }
    assert normalized.keys() == certificates.keys() and len(normalized) == 48
    for key, values in normalized.items():
        assert values == certificates[key], (key, values, certificates[key])


def main():
    archive = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, nargs="?", default=archive)
    args = parser.parse_args()
    compare_held(args.work)
    compare_full(args.work, archive)
    print("Matched the independent results for all 284 held-out rows and 48 full-table rows.")


if __name__ == "__main__":
    main()
