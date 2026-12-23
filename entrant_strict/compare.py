"""Cross-check strict graphs against the archived ties-count experiment."""
from argparse import ArgumentParser
from csv import DictReader, DictWriter
from gzip import open as gzip_open
import json
from pathlib import Path

from data import wei
import numpy as np
from verify import strict_active_boundaries


def read_json(path):
    with gzip_open(path, "rt") as stream:
        return json.load(stream)


def identities(entries):
    return {(p, q) for p, q, *_ in entries}


def check_relaxation_boundary(record, ranks, policy, edge, witness):
    """Prove a discarded weak edge impossible by independent rational enumeration."""
    n, g, m = ranks.shape
    mask = np.eye(g, dtype=np.int64)
    weight_rows = mask if record["space"] == "simplex" else 4 * g * mask - 3
    old = (ranks[:, :, :, None] > ranks[:, :, None, :]).sum(axis=(0, 3))
    claims = [record["pairs"][i] for i in edge]
    qualify = [4 * (old[:, b] - old[:, a]) - n for a, b in claims]
    effects = []
    for a, b in claims:
        # Opponent-favorable score placement for this one comparison.
        entrant = np.where(ranks[:, :, b] < ranks[:, :, a], ranks[:, :, b], ranks.max(axis=2))
        effects.append((entrant < ranks[:, :, b]).sum(axis=0) -
                       (entrant < ranks[:, :, a]).sum(axis=0))
    witness_drop, w = witness
    w = np.array(w, dtype=object)
    checked = 0
    confirmed_boundary = False
    for drop in ([-1] if policy == "addition" else range(-1, m)):
        if any(drop in claim for claim in claims):
            continue
        retained = [i for i in range(m) if i != drop]
        new = (ranks[:, :, :, None] > ranks[:, :, None, retained]).sum(axis=(0, 3))
        loss = [new[:, a] - new[:, b] - effect for (a, b), effect in zip(claims, effects)]
        if drop == witness_drop:
            assert sum(w) > 0 and min(weight_rows @ w) >= 0
            assert min(np.array(qualify) @ w) >= 0
            values = np.array(loss) @ w
            assert min(values) == 0
            confirmed_boundary = True
        forms = [tuple(map(int, row)) for row in (*weight_rows, *qualify, *loss)]
        assert not strict_active_boundaries(forms, g), (record["tag"], edge, drop)
        checked += 1
    assert confirmed_boundary
    a, b, c, d = (record["names"][v] for claim in claims for v in claim)
    return dict(
        tag=record["tag"], space=record["space"], policy=policy,
        claim1_a=a, claim1_b=b, claim2_a=c, claim2_b=d,
        weak_witness_exit="" if witness_drop == -1 else record["names"][witness_drop],
        strict_scenarios_excluded=checked,
    )


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def relaxed_optima(path):
    with (path / "relaxed_views.csv").open(newline="") as stream:
        return {
            (row["tag"], row["space"], row["policy"]): int(row["relaxed_one"])
            for row in DictReader(stream)
        }


def compare(weak, strict):
    old_optima = relaxed_optima(weak)
    assert len(old_optima) == 48 and old_optima == relaxed_optima(strict)
    old_relaxed = read_json(weak / "relaxed_only_edges.json.gz")
    new_relaxed = read_json(strict / "relaxed_only_edges.json.gz")
    assert len(old_relaxed) == 24
    assert old_relaxed.keys() == new_relaxed.keys()
    records = []
    differences = {}
    for key in sorted(old_relaxed):
        old = read_json(weak / f"{key}.json.gz")
        new = read_json(strict / f"{key}.json.gz")
        assert old["names"] == new["names"]
        assert old["pairs"] == new["pairs"]
        assert old["results"].keys() == new["results"].keys()
        for policy, prior in old["results"].items():
            fresh = new["results"][policy]
            prior_risk = {p for p, *_ in prior["risky"]}
            fresh_risk = {p for p, *_ in fresh["risky"]}
            prior_edges = identities(prior["witnesses"])
            fresh_edges = identities(fresh["witnesses"])
            prior_extra = {(p, q): rest for p, q, *rest in old_relaxed[key].get(policy, [])}
            fresh_extra = identities(new_relaxed[key].get(policy, []))
            assert prior_risk == fresh_risk, (key, policy, "risky")
            assert prior_edges == fresh_edges, (key, policy, "exact")
            assert fresh_extra <= prior_extra.keys(), (key, policy, "relaxed")
            assert (prior["zero"], prior["one"], prior["greedy"]) == (
                fresh["zero"], fresh["one"], fresh["greedy"]
            )
            removed = prior_extra.keys() - fresh_extra
            for edge in sorted(removed):
                differences.setdefault(new["tag"], []).append((new, policy, edge, prior_extra[edge]))
            records.append(dict(
                tag=new["tag"], space=new["space"], policy=policy,
                eligible=len(new["pairs"]), risky=len(fresh_risk), exact=len(fresh_edges),
                weak_relaxed=len(prior_edges) + len(prior_extra) if policy != "deletion" else "",
                strict_relaxed=len(fresh_edges) + len(fresh_extra) if policy != "deletion" else "",
                relaxed_edges_lost=len(removed),
            ))
    write_rows(strict / "rule_comparison.csv", records)
    boundary = []
    for tag, ranks, *_ in wei():
        for record, policy, edge, witness in differences.pop(tag, []):
            boundary.append(check_relaxation_boundary(record, ranks, policy, edge, witness))
    assert not differences
    if boundary:
        write_rows(strict / "relaxed_weak_only.csv", boundary)
    print(f"Matched direction and exact edge identities in {len(records)} view/space/policy rows.")
    print(f"Independently confirmed {len(boundary)} tie-only relaxed edges cannot strictly reverse.")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("weak", type=Path)
    parser.add_argument("strict", type=Path)
    args = parser.parse_args()
    compare(args.weak, args.strict)
