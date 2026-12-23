"""Check the archived counts and all template scenarios by direct raw reranking."""

from argparse import ArgumentParser
from collections import defaultdict
from csv import DictReader
from pathlib import Path

import numpy as np

from run import TAGS, read_view


def read_ranks(file):
    cases = defaultdict(dict)
    names = set()
    with file.open(newline="", encoding="utf-8-sig") as stream:
        reader = DictReader(stream)
        columns = [header for header in reader.fieldnames if header.startswith("Rank_")]
        for row in reader:
            case = cases[row["DataSet"], row["op"]]
            name = row["method"]
            if name in case:
                raise ValueError("Duplicate score row")
            case[name] = [int(row[column]) for column in columns]
            names.add(name)
    complete = [case for case in cases.values() if set(case) == names]
    if file.name.startswith("genetic"):
        names.remove("CPA")
    names = sorted(names)
    ranks = np.asarray([[case[name] for name in names] for case in complete], dtype=np.int64)
    return names, ranks.transpose(0, 2, 1)


def verify(raw, expected):
    g, m, _ = expected.shape
    if not np.array_equal((raw[..., None] > raw[:, :, None, :]).sum(axis=0), expected):
        raise ValueError("Archived strict-win count tensor differs from raw orders")
    original = expected.sum(axis=2)
    scenarios = 0
    for drop in range(-1, m):
        remaining = [k for k in range(m) if k != drop]
        existing = raw[:, :, remaining]
        scores = original[:, remaining].copy()
        if drop >= 0:
            scores -= expected[:, remaining, drop]
        for template in [-1, *remaining]:
            if template == -1:
                rows = existing
                predicted = scores
            else:
                rows = np.concatenate((existing, raw[:, :, template:template+1]), axis=2)
                predicted = scores + expected[:, remaining, template]
            direct = (existing[..., None] > rows[:, :, None, :]).sum(axis=(0, 3))
            if not np.array_equal(direct, predicted):
                raise ValueError(f"Template rank sums differ at withdrawal {drop}, template {template}")
            scenarios += 1
    return scenarios


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    total = 0
    for tag in TAGS:
        base, size = tag.rsplit("_", 1)
        n, names, counts = read_view(args.bundle, tag)
        raw_names, ranks = read_ranks(args.inputs / f"{base}_performance_top{size}.csv")
        if names != raw_names or ranks.shape != (n, counts.shape[0], len(names)):
            raise ValueError(f"{tag}: raw roster metadata differs from the archive")
        count = verify(ranks, counts)
        total += count
        print(tag, count, flush=True)
    print(f"{total} template and withdrawal scenarios verified")


if __name__ == "__main__":
    main()
