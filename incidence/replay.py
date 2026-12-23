"""Replay the weight draws at the quarter-rank reporting margin."""
import csv
from pathlib import Path

import numpy as np

from data import wei


ROOT = Path(__file__).resolve().parent
N = 4096
SEED = 7044
MARGIN = 0.25
EPS = 1e-12
RADII = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


def direct_rank_totals(ranks):
    """Count strict predecessors on each metric, summed over all cases."""
    return (ranks[..., None] > ranks[..., None, :]).sum(axis=(0, 3))


def direct_gaps(ranks):
    n, g, m = ranks.shape
    first, second = np.where(~np.eye(m, dtype=bool))
    full = direct_rank_totals(ranks)
    before = full[:, second] - full[:, first]
    after = np.zeros((g, len(first), m), dtype=np.int64)
    valid = np.zeros((len(first), m), dtype=bool)
    for removed in range(m):
        keep = np.arange(m) != removed
        live = direct_rank_totals(ranks[:, :, keep])
        remap = keep.cumsum() - 1
        survive = keep[first] & keep[second]
        valid[:, removed] = survive
        after[:, survive, removed] = (
            live[:, remap[second[survive]]] - live[:, remap[first[survive]]]
        )
    return first, second, before / n, after / n, valid


def evaluate(weights, before, after, valid):
    gap = weights @ before
    eligible = gap >= MARGIN - EPS
    post = (weights @ after.reshape(len(weights[0]), -1)).reshape(
        len(weights), *valid.shape
    )
    nonpositive = (post < EPS) & valid
    lost = eligible[:, :, None] & nonpositive
    return eligible, nonpositive, lost


def count_overlap(near, full):
    return dict(
        near=int(near.sum()), full=int(full.sum()), both=int((near & full).sum()),
        near_only=int((near & ~full).sum()), full_only=int((~near & full).sum()),
        neither=int((~near & ~full).sum()),
    )


def export(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    comparison = []
    per_radius = []
    directions = []
    triples = []
    originals = []
    switches = []
    for tag, ranks, names, metrics, _, _ in wei():
        _, g, _ = ranks.shape
        first, second, before, after, valid = direct_gaps(ranks)
        rng = np.random.default_rng(SEED)
        rng.dirichlet(np.ones(g), size=N)  # Batch consumed by the original equal-weight arm.
        for batch in ("original_near", "original_full"):
            v = rng.dirichlet(np.ones(g), size=N)
            for rho in RADII:
                w = (1 - rho) / g + rho * v
                eligible, can_lose, lost = evaluate(w, before, after, valid)
                affected = lost.any(axis=2)
                per_radius.append(dict(
                    tag=tag, batch=batch, rho=rho, draws=N,
                    affected=int(affected.any(axis=1).sum()),
                    qualifying_checks=int(eligible.sum() * (len(names) - 2)),
                    failed_checks=int(lost.sum()),
                ))
                if rho == 0.25:
                    n_eligible, n_can_lose, n_lost = eligible, can_lose, lost
                elif rho == 1.0:
                    f_eligible, f_can_lose, f_lost = eligible, can_lose, lost

            nd = n_lost.any(axis=2)
            fd = f_lost.any(axis=2)
            na = nd.any(axis=1)
            fa = fd.any(axis=1)
            comparison.append(dict(tag=tag, batch=batch, **count_overlap(na, fa)))
            if batch == "original_near":
                originals.append(dict(tag=tag, rho=0.25, affected=int(na.sum())))
            if batch == "original_full":
                originals.append(dict(tag=tag, rho=1, affected=int(fa.sum())))

            pairs = np.flatnonzero(nd.any(axis=0) | fd.any(axis=0))
            for p in pairs:
                a, b = names[first[p]], names[second[p]]
                common = dict(tag=tag, batch=batch, a=a, b=b)
                directions.append(dict(
                    **common, **count_overlap(nd[:, p], fd[:, p]),
                    near_only_in_view=int((nd[:, p] & ~fa).sum()),
                    full_only_in_view=int((fd[:, p] & ~na).sum()),
                    near_sole_direction=int((nd[:, p] & (nd.sum(axis=1) == 1)).sum()),
                    full_sole_direction=int((fd[:, p] & (fd.sum(axis=1) == 1)).sum()),
                    equal_original_gap=float(before[:, p].mean()),
                    metrics="|".join(metrics),
                    original_gaps="|".join(map(str, before[:, p])),
                ))
                for k in np.flatnonzero(n_lost[:, p].any(axis=0) | f_lost[:, p].any(axis=0)):
                    n = n_lost[:, p, k]
                    f = f_lost[:, p, k]
                    triples.append(dict(
                        **common, drop=names[k], **count_overlap(n, f),
                        near_view_only=int((n & ~fa).sum()),
                        full_view_only=int((f & ~na).sum()),
                        near_only_full_below_original_margin=int((n & ~f_eligible[:, p]).sum()),
                        near_only_full_after_positive=int((n & ~f_can_lose[:, p, k]).sum()),
                        near_only_both_fail_conditions=int(
                            (n & ~f_eligible[:, p] & ~f_can_lose[:, p, k]).sum()
                        ),
                        full_only_near_below_original_margin=int((f & ~n_eligible[:, p]).sum()),
                        full_only_near_after_positive=int((f & ~n_can_lose[:, p, k]).sum()),
                        full_only_both_fail_conditions=int(
                            (f & ~n_eligible[:, p] & ~n_can_lose[:, p, k]).sum()
                        ),
                        equal_original_gap=float(before[:, p].mean()),
                        equal_retained_gap=float(after[:, p, k].mean()),
                        metrics="|".join(metrics),
                        original_gaps="|".join(map(str, before[:, p])),
                        retained_gaps="|".join(map(str, after[:, p, k])),
                    ))
            for i in np.flatnonzero(na | fa):
                switches.append(dict(
                    tag=tag, batch=batch, draw=i, near=int(na[i]), full=int(fa[i]),
                    v="|".join(map(str, v[i])),
                    near_directions="|".join(
                        f"{names[first[p]]}>{names[second[p]]}" for p in np.flatnonzero(nd[i])
                    ),
                    full_directions="|".join(
                        f"{names[first[p]]}>{names[second[p]]}" for p in np.flatnonzero(fd[i])
                    ),
                ))

    with Path("results/practice.csv").open(newline="") as f:
        reference = {
            (r["tag"], {"near": 0.25, "simplex": 1}[r["family"]]): r
            for r in csv.DictReader(f)
            if r["family"] in {"near", "simplex"} and float(r["t"]) == MARGIN
        }
    assert len(originals) == len(reference) == 24
    for r in originals:
        expected = reference[r["tag"], r["rho"]]
        assert r["affected"] == int(expected["any"]), (r, expected)
        matching_batch = "original_near" if r["rho"] == 0.25 else "original_full"
        actual = next(
            a for a in per_radius if a["tag"] == r["tag"] and a["rho"] == r["rho"]
            and a["batch"] == matching_batch
        )
        assert actual["qualifying_checks"] == int(expected["eligible"]), (actual, expected)
        assert actual["failed_checks"] == int(expected["lost"]), (actual, expected)

    export("matched_views.csv", comparison)
    export("radius_sweep.csv", per_radius)
    export("matched_directions.csv", directions)
    export("matched_triples.csv", triples)
    export("original_views.csv", originals)
    export("affected_draws.csv", switches)


if __name__ == "__main__":
    run()

