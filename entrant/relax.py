"""Optimistic edge relaxation: independent entrant orders for the two claims."""
from argparse import ArgumentParser
from collections import defaultdict
from csv import DictWriter
from gzip import open as gzip_open, GzipFile
from itertools import combinations
import json
from pathlib import Path
from time import monotonic

import numpy as np

from core import matrix
from data import wei
from joint import clip
from one_correction import maxind
from run import actual_weight, eligible_poly, form, generating_simplex, two_halfspaces
from verify import verify_optimum


HERE = Path(__file__).resolve().parent


def relax(record, ranks):
    t0 = monotonic()
    n, g, m = ranks.shape
    space = record["space"]
    pairs = np.asarray(record["pairs"])
    a, b = pairs.T
    C = matrix(ranks)
    contribution = (C[:, b, :] - C[:, a, :]).transpose(1, 2, 0)
    original = contribution.sum(axis=1)
    full = [form(4 * total - n, space) for total in original]
    adverse = -(ranks[:, :, b] < ranks[:, :, a]).sum(axis=0).T
    simplex = generating_simplex(g)
    base = [eligible_poly(simplex, f, g) for f in full]
    exact = {
        key: {(p, q) for p, q, *_ in record["results"][key]["witnesses"]}
        for key in ("addition", "both")
    }
    independent = {key: set() for key in exact}
    novel = {key: [] for key in exact}
    for drop in range(-1, m):
        key = "addition" if drop == -1 else "both"
        live_after = (original if drop == -1 else original - contribution[:, drop]) + adverse
        eligible_risk = [
            p for p, pair in enumerate(pairs)
            if drop not in pair and clip(base[p], form(-live_after[p], space), 1 << (g + 1))
        ]
        for p, q in combinations(eligible_risk, 2):
            if (p, q) in independent[key] or (p, q) in exact[key]:
                continue
            poly = eligible_poly(base[p], full[q], g + 1)
            witness = two_halfspaces(poly, live_after[p], live_after[q], g, space)
            if witness:
                independent[key].add((p, q))
                novel[key].append([p, q, drop, actual_weight(witness[0][0], space)])
        if drop == -1:
            independent["both"].update(independent["addition"] - exact["both"])
            novel["both"].extend(w for w in novel["addition"] if tuple(w[:2]) not in exact["both"])

    rows = []
    for key in exact:
        combined = exact[key] | independent[key]
        chosen, greedy, _ = maxind(len(pairs), sorted(combined))
        upper = verify_optimum(len(pairs), combined, chosen)
        fields = record["results"][key]
        assert len(chosen) <= fields["one"]
        assert fields["zero"] <= len(chosen)
        assert len(novel[key]) == len(independent[key]) == len(combined) - len(exact[key])
        rows.append(dict(
            tag=record["tag"], space=space, policy=key, eligible=len(pairs),
            zero=fields["zero"], exact_edges=len(exact[key]), relaxed_edges=len(combined),
            extra_edges=len(novel[key]), exact_one=fields["one"], relaxed_one=len(chosen),
            greedy=greedy, upper_nodes=upper
        ))
        print(rows[-1], round(monotonic() - t0, 2), flush=True)
    return rows, novel


if __name__ == "__main__":
    arg = ArgumentParser()
    arg.add_argument("--tags", nargs="*")
    arg.add_argument("--spaces", nargs="+", choices=("simplex", "near"), default=["simplex", "near"])
    args = arg.parse_args()
    rows = []
    all_novel = {}
    for tag, ranks, *_ in wei():
        if args.tags is not None and tag not in args.tags:
            continue
        for space in args.spaces:
            with gzip_open(HERE / f"{tag}.{space}.json.gz", "rt") as stream:
                rec = json.load(stream)
            data, novel = relax(rec, ranks)
            rows.extend(data)
            all_novel[f"{tag}.{space}"] = novel
    if args.tags is None:
        with (HERE / "relaxed_views.csv").open("w", newline="") as stream:
            writer = DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        totals = defaultdict(lambda: defaultdict(int))
        for row in rows:
            agg = totals[row["space"], row["policy"]]
            for k in ("eligible", "zero", "exact_edges", "relaxed_edges", "extra_edges", "exact_one", "relaxed_one", "greedy", "upper_nodes"):
                agg[k] += row[k]
        with (HERE / "relaxed_totals.csv").open("w", newline="") as stream:
            writer = DictWriter(stream, fieldnames=["space", "policy", *next(iter(totals.values()))])
            writer.writeheader()
            writer.writerows(dict(space=s, policy=p, **stats) for (s, p), stats in totals.items())
        with (HERE / "relaxed_only_edges.json.gz").open("wb") as raw, GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as stream:
            stream.write(json.dumps(all_novel, separators=(",", ":")).encode())

