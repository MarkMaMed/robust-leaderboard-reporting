import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("vertices")


def scenarios(table, corrections, exclude_cpa):
    names = sorted(table["method"].unique())
    metrics = [key for key in table if key.startswith("Rank_")]
    full = len(names)
    cases = []
    for _, case in table.groupby(["DataSet", "op"], sort=False):
        if len(case) != full:
            if corrections:
                raise ValueError("incomplete archive correction")
            continue
        cases.append(case.set_index("method").loc[names, metrics].to_numpy().T)
    orders = np.array(cases, dtype=np.int64)
    if exclude_cpa:
        obsolete = names.index("CPA")
        names.pop(obsolete)
        orders = np.delete(orders, obsolete, axis=2)
    archives = [("CPA",)] if corrections else (
        choice for d in (1, 2) for choice in combinations(names, d)
    )
    cases, dimensions, _ = orders.shape
    # Number of methods that precede the row method, criterion by criterion.
    # Strict comparison implements competition ties.
    order_count = (orders[:, :, :, None] > orders[:, :, None, :]).sum(axis=0)
    full_ranks = order_count.sum(axis=2)
    for departures in archives:
        keep = [i for i, method in enumerate(names) if method not in departures]
        remaining_ranks = order_count[:, :, keep].sum(axis=2)
        raw = []
        for a in keep:
            for b in keep:
                if a == b:
                    continue
                initial = 4 * (full_ranks[:, b] - full_ranks[:, a]) - cases
                surviving = remaining_ranks[:, a] - remaining_ranks[:, b]
                if initial.max() < 0 or surviving.max() < 0:
                    continue
                raw.append((names[a], names[b], initial, surviving))
        spaces = ("near", "simplex", "uniform") if corrections else ("near", "simplex")
        for space in spaces:
            identity = np.eye(dimensions, dtype=np.int64)
            if space == "simplex":
                basis = identity
            elif space == "near":
                basis = dimensions * identity + 3
            else:
                basis = np.ones((1, dimensions), dtype=np.int64)
            vectors = []
            for a, b, initial, surviving in raw:
                f, h = (basis @ row for row in (initial, surviving))
                if f.max() >= 0 and h.max() >= 0:
                    vectors.append((a, b, f, h))
            yield "|".join(departures), space, dimensions, vectors


def main():
    sources = {
        "primary": json.loads(Path("results/joint.json").read_text()),
        "correction": json.loads(Path("results/correction.json").read_text()),
    }
    expected = {
        (kind, r["tag"], r["space"], r["drop"]): r
        for kind, rows in sources.items()
        for r in rows
    }
    lines = {4: [], 6: []}
    registry = []
    for path in sorted(Path("inputs").glob("*_performance_top*.csv")):
        table = pd.read_csv(path)
        tag = path.stem.replace("_performance_top", "_")
        assert not table.duplicated(["DataSet", "op", "method"]).any(), tag
        kinds = ("primary", "correction") if tag.startswith("genetic") else ("primary",)
        for kind in kinds:
            for drop, space, g, directions in scenarios(
                table, kind == "correction", kind == "primary" and tag.startswith("genetic")
            ):
                r = expected.pop((kind, tag, space, drop))
                assert len(r["weights"]) == g
                q = len(directions[0][2]) if directions else (1 if space == "uniform" else g)
                ident = len(registry)
                lines[g].append((r["individual"], f"{ident} {q} {len(directions)}\n" + "".join(
                    " ".join(map(str, np.concatenate((f, h)))) + "\n"
                    for _, _, f, h in directions
                )))
                registry.append(dict(kind=kind, tag=tag, space=space, drop=drop, expected=r,
                                     directions=[(a, b) for a, b, _, _ in directions]))
    assert not expected, expected
    for g, payload in lines.items():
        (ROOT / f"g{g}.txt").write_text("".join(line for _, line in sorted(payload, key=lambda item: item[0])))
    (ROOT / "scenarios.json").write_text(json.dumps(registry))


if __name__ == "__main__":
    main()

