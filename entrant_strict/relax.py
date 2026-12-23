"""Strict-reversal graph with independently placed entrants for the two claims."""
from argparse import ArgumentParser
from collections import defaultdict
from csv import DictWriter
from gzip import open as gzip_open, GzipFile
from itertools import combinations
import json
from time import monotonic

import numpy as np

from data import wei
from one_correction import maxind
from run import OUT, actual_weight, eligible_poly, form, generating_simplex
from strict import strict_region
from verify import verify_optimum


def relax(record, ranks):
    started = monotonic()
    n, g, m = ranks.shape
    space = record["space"]
    pairs = record["pairs"]
    total = (ranks[:, :, :, None] > ranks[:, :, None, :]).sum(axis=(0, 3))
    before = np.array([total[:, b] - total[:, a] for a, b in pairs])
    full = [form(4 * gap - n, space) for gap in before]
    root = generating_simplex(g)
    base = [eligible_poly(root, f, g) for f in full]
    exact = {
        key: {(p, q) for p, q, *_ in record["results"][key]["witnesses"]}
        for key in ("addition", "both")
    }
    # Construct each adverse threshold independently from the raw orders.
    entrants = [
        np.where(ranks[:, :, b] < ranks[:, :, a], ranks[:, :, b], ranks.max(axis=2))
        for a, b in pairs
    ]
    adverse = np.array([
        (threshold < ranks[:, :, b]).sum(axis=0) - (threshold < ranks[:, :, a]).sum(axis=0)
        for (a, b), threshold in zip(pairs, entrants)
    ])
    relaxed = {key: {} for key in exact}
    risky = {key: set() for key in exact}
    for drop in range(-1, m):
        key = "addition" if drop == -1 else "both"
        retained = [i for i in range(m) if i != drop]
        reranked = (ranks[:, :, :, None] > ranks[:, :, None, retained]).sum(axis=(0, 3))
        live_after = np.array([reranked[:, b] - reranked[:, a] for a, b in pairs]) + adverse
        loss = [form(-gap, space) for gap in live_after]
        eligible_risk = [
            p for p, pair in enumerate(pairs)
            if drop not in pair and strict_region(base[p], (loss[p],), g + 1)
        ]
        risky[key].update(eligible_risk)
        for p, q in combinations(eligible_risk, 2):
            if (p, q) in relaxed[key]:
                continue
            poly = eligible_poly(base[p], full[q], g + 1)
            region = strict_region(poly, (loss[p], loss[q]), g + 2)
            if region is not None:
                w = actual_weight(region[1], space)
                assert min(w) >= 0 and sum(w) > 0
                assert space == "simplex" or 4 * g * min(w) >= 3 * sum(w)
                for i in (p, q):
                    assert 4 * sum(a * int(v) for a, v in zip(w, before[i])) >= n * sum(w)
                    assert sum(a * int(v) for a, v in zip(w, live_after[i])) < 0
                relaxed[key][p, q] = [drop, w]
        if drop == -1:
            relaxed["both"].update(relaxed["addition"])
            risky["both"].update(risky["addition"])

    rows = []
    novel = {}
    lists = {}
    for key in exact:
        combined = set(relaxed[key])
        assert exact[key] <= combined
        chosen, greedy, _ = maxind(len(pairs), sorted(combined))
        upper = verify_optimum(len(pairs), combined, chosen)
        fields = record["results"][key]
        assert risky[key] == {i for i, *_ in fields["risky"]}
        assert fields["zero"] <= len(chosen) <= fields["one"]
        novel[key] = [[p, q, *relaxed[key][p, q]] for p, q in sorted(combined - exact[key])]
        lists[key] = chosen
        rows.append(dict(
            tag=record["tag"], space=space, policy=key, eligible=len(pairs),
            zero=fields["zero"], exact_edges=len(exact[key]), relaxed_edges=len(combined),
            extra_edges=len(novel[key]), exact_one=fields["one"], relaxed_one=len(chosen),
            greedy=greedy, upper_nodes=upper,
        ))
        print(rows[-1], round(monotonic() - started, 2), flush=True)
    return rows, novel, lists


def main():
    parser = ArgumentParser()
    parser.add_argument("--tags", nargs="*")
    parser.add_argument("--spaces", nargs="+", choices=("simplex", "near"), default=["simplex", "near"])
    args = parser.parse_args()
    rows = []
    all_novel = {}
    all_lists = {}
    for tag, ranks, *_ in wei():
        if args.tags is not None and tag not in args.tags:
            continue
        for space in args.spaces:
            key = f"{tag}.{space}"
            with gzip_open(OUT / f"{key}.json.gz", "rt") as stream:
                rec = json.load(stream)
            data, all_novel[key], all_lists[key] = relax(rec, ranks)
            rows.extend(data)
    if args.tags is not None:
        return
    with (OUT / "relaxed_views.csv").open("w", newline="") as stream:
        writer = DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    totals = defaultdict(lambda: defaultdict(int))
    for row in rows:
        aggregate = totals[row["space"], row["policy"]]
        for k in ("eligible", "zero", "exact_edges", "relaxed_edges", "extra_edges", "exact_one", "relaxed_one", "greedy", "upper_nodes"):
            aggregate[k] += row[k]
    with (OUT / "relaxed_totals.csv").open("w", newline="") as stream:
        writer = DictWriter(stream, fieldnames=["space", "policy", *next(iter(totals.values()))])
        writer.writeheader()
        writer.writerows(dict(space=s, policy=p, **stats) for (s, p), stats in totals.items())
    for name, records in (("relaxed_only_edges", all_novel), ("relaxed_lists", all_lists)):
        with (OUT / f"{name}.json.gz").open("wb") as raw, GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as stream:
            stream.write(json.dumps(records, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
