"""Regression checks for strict reader-certificate replay."""

from argparse import ArgumentParser
from copy import deepcopy
from itertools import product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import csv
import gzip
import json
import shutil

import verify


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def reject(label, check, expected):
    try:
        check()
    except verify.InvalidCertificate as exc:
        need(expected in str(exc), f"{label}: rejected for the wrong reason ({exc})")
        print(f"Rejected {label}: {expected}")
    else:
        raise RuntimeError(f"accepted corrupted {label}")


def replace(data, path, value):
    for index in path[:-1]:
        data = data[index]
    data[path[-1]] = value


def write(path, value):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(value, stream)


def test_mathematics():
    first, second = verify.cut_tables(3)
    for a, b, c, d in product(range(1, 4), repeat=4):
        key = a, b, c, d

        def value(cut):
            return int(cut < b) - int(cut < a), int(cut < d) - int(cut < c)

        vectors = {value(cut) for cut in range(4)}
        frontier = {x for x in vectors if not any(y != x and y[0] <= x[0] and y[1] <= x[1]
                                                  for y in vectors)}
        old = min(x for x, _ in vectors), min(y for _, y in vectors)
        expected = {old} if old in vectors else {(old[0], old[1] + 1), (old[0] + 1, old[1])}
        need({value(first[key]), value(second[key])} == frontier == expected,
             f"cut frontier differed for {key}")
    generator = Random(90342)
    for _ in range(1000):
        g = generator.randrange(1, 5)
        x = [generator.randrange(6) for _ in range(g)]
        y = [generator.randrange(6) for _ in range(g)]
        cap = [generator.randrange(4) for _ in range(g)]
        l = generator.randrange(-2, verify.dot(x, cap) + 3)
        r = generator.randrange(-2, verify.dot(y, cap) + 3)
        feasible = any(verify.dot(x, k) <= l and verify.dot(y, k) >= r
                       for k in product(*(range(c + 1) for c in cap)))
        need(verify.exclude(x, y, cap, l, r) != feasible,
             f"integer exclusion disagreed with enumeration: {(x, y, cap, l, r)}")
    print("Passed all 81 local tied-endpoint patterns and 1,000 bounded integer enumerations.")


def test_certificates(bundle, inputs, certs, bound, work):
    tag = "chemical_combo_5000"
    chosen = "chemical_combo_5000.near.both.json.gz"
    for space, policy in verify.SETTINGS:
        filename = f"{tag}.{space}.{policy}.json.gz"
        shutil.copyfile(certs / filename, work / filename)
    task = bundle, inputs, work, bound, tag
    _, original, counts = verify.verify_view(task)
    need(len(original) == 4 and counts[0] > 0, "unmodified fixture did not verify")
    target = work / chosen
    certificate = verify.load(target)
    tests = [
        ("half step", ("union", 0, 5, 0), 0.5, "floating-point"),
        ("integral float step", ("union", 0, 5, 0), 0.0, "floating-point"),
        ("non-finite step", ("union", 0, 5, 0), float("nan"), "non-finite"),
        ("boolean step", ("union", 0, 5, 0), False, "expected integer"),
        ("bad step dimension", ("union", 0, 5), [0, 0, 0], "malformed list"),
        ("step outside edge capacity", ("union", 0, 5, 0), 50, "steps exceed capacity"),
        ("valid-range steps that do not defeat both leads", ("union", 4, 5), [0, 0, 0, 0],
         "do not defeat both comparisons"),
        ("out-of-range vertex", ("union", 0, 1), 1000, "expected integer"),
        ("negative vertex", ("union", 0, 0), -1, "expected integer"),
        ("boolean vertex", ("union", 0, 0), False, "expected integer"),
        ("endpoint departure", ("union", 0, 2), 1, "departure removes an endpoint"),
        ("float weight", ("union", 0, 3, 0), 5808.0, "floating-point"),
        ("boolean weight", ("union", 0, 3, 0), True, "expected integer"),
        ("negative weight", ("union", 0, 3, 0), -1, "expected integer"),
        ("oversized weight", ("union", 0, 3, 0), 10**80, "out-of-range JSON integer"),
        ("zero weight", ("union", 0, 3), [0, 0, 0, 0], "zero weight"),
        ("out-of-domain weight", ("union", 0, 3), [1, 0, 0, 0], "outside the near-equal domain"),
        ("wrong weight dimension", ("union", 0, 3), [1, 1], "malformed list"),
        ("duplicate list", ("union_list", 1), certificate["union_list"][0], "duplicate selected vertex"),
        ("list with a conflict", ("union_list", 0), 0, "selected list contains a conflict"),
        ("suboptimal list", ("union_list",), certificate["union_list"][:-1], "upper bound failed"),
        ("keep outside archived list", ("keep", 0), 0, "outside the archived list"),
        ("wrong summary count", ("summary", "union_length"), 1, "incorrect summary union_length"),
        ("boolean summary count", ("summary", "keep"), True, "expected integer"),
        ("duplicate separate edge", ("separate", 1), certificate["separate"][0], "duplicate edge"),
        ("missing separate edge", ("separate",), certificate["separate"][:-1],
         "reconstructed separate-position graph differs"),
        ("wrong comparison order", ("pairs", 0), certificate["pairs"][1],
         "incorrect eligible comparison order"),
    ]
    for label, path, value, expected in tests:
        corrupted = deepcopy(certificate)
        replace(corrupted, path, value)
        write(target, corrupted)
        reject(label, lambda: verify.verify_view(task), expected)
    corrupted = deepcopy(certificate)
    omitted = corrupted["union"].pop()
    need(omitted[:2] == [10, 13], "unexpected omission fixture")
    for field in ("union_edges", "union_on_stored"):
        corrupted["summary"][field] -= 1
    # This fixture has two later risky departure contexts for this edge.
    corrupted["summary"]["contexts"] += 2
    write(target, corrupted)
    reject("omitted feasible common edge", lambda: verify.verify_view(task),
           "omitted edge has a feasible update")
    with gzip.open(target, "wt", encoding="utf-8") as stream:
        stream.write('{"summary": null, "summary": null}')
    reject("duplicate JSON key", lambda: verify.verify_view(task), "duplicate JSON key")


def test_csv(bundle, certs, work):
    records = [verify.load(certs / f"{tag}.{space}.{policy}.json.gz")["summary"]
               for tag in verify.VIEWS for space, policy in verify.SETTINGS]
    for filename in ("views.csv", "totals.csv"):
        shutil.copyfile(certs / filename, work / filename)
    verify.check_tables(bundle, work, records)
    for filename in ("views.csv", "totals.csv"):
        path = work / filename
        with path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            rows = list(reader)
            fields = reader.fieldnames
        rows[0]["union_length"] = str(int(rows[0]["union_length"]) - 1)
        with path.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        reject(f"tampered {filename}", lambda: verify.check_tables(bundle, work, records),
               "union_length differs")
        shutil.copyfile(certs / filename, path)


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ("bundle", "inputs", "output", "bound"):
        parser.add_argument("--" + flag, required=True, type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    test_mathematics()
    with TemporaryDirectory(prefix="reader-tampering-") as directory:
        work = Path(directory)
        test_certificates(args.bundle, args.inputs, args.output, args.bound, work)
        test_csv(args.bundle, args.output, work)
    print("All tampering regressions passed.")


if __name__ == "__main__":
    main()

