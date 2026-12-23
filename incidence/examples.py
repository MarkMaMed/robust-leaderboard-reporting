"""Summarize named examples and find explicit matched-ray witnesses."""
from pathlib import Path

import numpy as np
import pandas as pd

from data import wei
from replay import direct_gaps, export


ROOT = Path(__file__).resolve().parent
DIRECTIONS = {
    "cellular_ood_5000": [
        ("SCREEN", "scDisInFact", "baseMLP"),
        ("baseReg", "scDisInFact", "baseMLP"),
        ("scPreGAN", "scDisInFact", "baseMLP"),
    ],
    "genetic_single_5000": [
        ("GeneCompass", "scouter", "baseMLP"),
        ("baseReg", "scouter", None),
    ],
    "chemical_single_5000": [
        ("chemCPA", "baseControl", "biolord"),
        ("chemCPA", "trainMean", None),
    ],
}
BATCH = "original_near"


def example(tag, a, b, drop, metrics, p, h, i, v, n):
    g = len(p)
    f0, f1 = p.mean(), p @ v[i]
    g0, g1 = h.mean(), h @ v[i]
    low, high = 0, 1
    for intercept, slope in ((f0 - 0.25, f1 - f0), (-g0, g0 - g1)):
        if slope > 0:
            low = max(low, -intercept / slope)
        elif slope < 0:
            high = min(high, -intercept / slope)
        else:
            assert intercept >= 0
    assert low <= high
    return dict(
        tag=tag, a=a, b=b, removed=drop, draw_index=i, metrics="|".join(metrics),
        full_weights="|".join(map(str, v[i])),
        near_weights="|".join(map(str, n[i])),
        original_equal=f0, retained_equal=g0, original_near=p @ n[i],
        retained_near=h @ n[i], original_full=f1, retained_full=g1,
        rho_min=low, rho_max=high,
    )


def run():
    draws = pd.read_csv(ROOT / "affected_draws.csv")
    original_draws = draws[draws.batch == BATCH]
    triples = pd.read_csv(ROOT / "matched_triples.csv")
    outputs = []
    for tag, ranks, names, metrics, _, _ in wei():
        if tag not in DIRECTIONS:
            continue
        _, g, _ = ranks.shape
        first, second, before, after, _ = direct_gaps(ranks)
        rng = np.random.default_rng(7044)
        rng.dirichlet(np.ones(g), size=4096)
        v = rng.dirichlet(np.ones(g), size=4096)
        near_weights = 0.75 / g + 0.25 * v
        tag_draws = original_draws[original_draws.tag == tag]
        tag_triples = triples[(triples.tag == tag) & (triples.batch == BATCH)]
        unions = {}
        all_near = tag_draws[tag_draws.near == 1]
        selected_directions = []
        for a, b, drop in DIRECTIONS[tag]:
            select_near = drop is not None
            subset = tag_triples[(tag_triples.a == a) & (tag_triples.b == b)]
            if drop is None:
                drop = subset.sort_values("full", ascending=False).iloc[0]["drop"]
            k = names.index(drop)
            hit = (first == names.index(a)) & (second == names.index(b))
            p = before[:, hit].squeeze()
            h = after[:, hit, k].squeeze()
            works_near = (near_weights @ p >= .25) & (near_weights @ h <= 0)
            works_full = (v @ p >= .25) & (v @ h <= 0)
            assert not (works_near & works_full).any()
            i = np.flatnonzero(works_near if select_near else works_full)[0]
            outputs.append(example(tag, a, b, drop, metrics, p, h, i, v, near_weights))
            if select_near:
                unions[a, b] = works_near
                selected_directions.append(f"{a}>{b}")
        hits = all_near.near_directions.str.split("|", regex=False)
        direction_union = hits.map(lambda ds: any(d in ds for d in selected_directions)).sum()
        print(tag, selected_directions, "near drop union", int(np.any(list(unions.values()), axis=0).sum()),
              "near directions union", direction_union, "of", len(all_near))

    export("examples.csv", outputs)


if __name__ == "__main__":
    run()

