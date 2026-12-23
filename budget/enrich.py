"""Additional exact capacity covers guided by the reporting relaxation."""
import argparse
import base64
from itertools import combinations_with_replacement
from math import gcd
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

import run as core


def weights_by_drop(g, m, witnesses):
    grid = {tuple(items.count(j) for j in range(g))
            for items in combinations_with_replacement(range(g), 7)}
    grid.add((1,) * g)
    data = [set(grid) for _ in range(m + 1)]
    for _, _, drop, w, _ in witnesses:
        if sum(w) < 10**10:
            divisor = gcd(*w)
            data[drop + 1].add(tuple(x // divisor for x in w))
    return [np.array(sorted(items), dtype=np.int64) for items in data]


def selection_snapshot(groups, size, k):
    active = [row for row in groups if len(row) > k]
    if not active:
        return np.ones(size)
    row = [i for i, members in enumerate(active) for _ in members]
    col = [i for members in active for i in members]
    matrix = coo_matrix((np.ones(len(row)), (row, col)), shape=(len(active), size)).tocsc()
    solution = linprog(-np.ones(size), A_ub=matrix, b_ub=np.full(len(active), k),
                       bounds=(0, 1), method="highs")
    assert solution.success
    return solution.x


def enrich(info, ranks, pairs, model, archived, rounds):
    gaps, effect, qualify, loss, _, _, n, g, m = model
    pairs_np = np.asarray(pairs)
    a, b = pairs_np.T
    refs = {tuple(row[0]): tuple(row[1:]) for row in info["groups"]}
    support = weights_by_drop(g, m, archived["witnesses"])
    # This float matrix only proposes entrant positions. All capacities are
    # checked against the original weak orders and exact integer weights.
    cut_effects = (ranks[..., None] < ranks[:, :, None, :]).astype(np.float32)
    for _ in range(rounds):
        previous = len(refs)
        for k in (2, 3):
            x = selection_snapshot(refs, len(pairs), k)
            for roster, ws in enumerate(support):
                drop = roster - 1
                eligible = (ws @ qualify.T >= 0) & (ws @ loss[roster].T >= 0)
                eligible &= (a != drop) & (b != drop) & (x > 1e-7)
                size = eligible.astype(float) @ x
                roomy = ws @ loss[roster].T
                variation = ws @ (-effect).T
                ease = np.clip(roomy / np.maximum(variation, 1), 0, 2)
                quality = size + 0.01 * np.sum(ease * eligible * x, axis=1)
                seen = set()
                for j in np.argsort(-quality, kind="stable"):
                    if size[j] <= k + 1e-5 or len(seen) >= 21:
                        break
                    active = tuple(np.flatnonzero(eligible[j]))
                    if active in seen:
                        continue
                    seen.add(active)
                    w = tuple(map(int, ws[j]))
                    for flavor in ((x * (0.15 + ease[j])), x, x * (1.0 + ease[j]) ** 3):
                        target = flavor * eligible[j]
                        method_cost = np.zeros(m, dtype=np.float32)
                        np.add.at(method_cost, b, target)
                        np.add.at(method_cost, a, -target)
                        objective = cut_effects @ method_cost
                        cuts = np.take_along_axis(ranks, objective.argmin(axis=2)[:, :, None], axis=2)
                        counts = (cuts < ranks).sum(axis=0)
                        group = core.losing_ids(qualify, gaps, pairs_np, model, (drop, w), counts)
                        if group in refs or len(group) <= k or sum(x[i] for i in group) <= k + 1e-5:
                            continue
                        encoded = base64.b64encode(cuts.astype(np.uint8).tobytes()).decode("ascii")
                        refs[group] = (drop, w, encoded)
        if len(refs) == previous:
            break
    used = {}
    for k in (2, 3):
        den, chosen, singles, objective = core.weighted_cover(refs, len(pairs), k)
        recipe = []
        for group, q in chosen:
            used.setdefault(group, len(used))
            recipe.append((used[group], q))
        earlier = info["upper"][str(k)]["integer_bound"]
        assert objective // den <= earlier
        info["upper"][str(k)] = dict(denominator=den, groups=recipe, singleton_numerators=singles,
                                     objective_numerator=objective, integer_bound=objective // den)
    count = len(refs) - len(info["groups"])
    info["candidate_groups"] += count
    info["groups"] = [[group, *refs[group]] for group in used]
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--tags", nargs="+")
    cfg = parser.parse_args()
    sys.path.insert(0, str(cfg.bundle.resolve() / "entrant_certificate"))
    import check as certificate

    cfg.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for tag in cfg.tags or certificate.TAGS:
        family, size = tag.rsplit("_", 1)
        ranks, names, _ = certificate.raw_ranks(cfg.inputs / f"{family}_performance_top{size}.csv", tag)
        assert ranks.min() > 0 and ranks.max() <= 255
        assert 4 * ranks.shape[0] * (ranks.shape[2] + 1) * 10**10 < np.iinfo(np.int64).max
        pairs, model = certificate.view_model(ranks, names, "simplex")
        shard = cfg.frozen / f"{tag}.json.gz"
        info = core.read_json(shard)
        base = core.read_json(cfg.bundle / "entrant_certificate" / "certificates" / f"{tag}.simplex.json.gz")
        data = core.read_json(cfg.bundle / "entrant" / f"{tag}.simplex.json.gz")["results"]["both"]
        count = enrich(info, ranks, pairs, model, data, cfg.rounds)
        path = cfg.output / shard.name
        core.write_json(path, info)
        row = core.verify_view(core.read_json(path), base, ranks, names, pairs, model, certificate)
        rows.append(row)
        print(count, row, flush=True)
    rows.append(dict(view="total", **{key: sum(row[key] for row in rows) for key in rows[0]
                                      if key != "view"}))
    with (cfg.output / "bounds.csv").open("w", encoding="utf-8", newline="") as out:
        writer = core.csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(rows[-1], flush=True)


if __name__ == "__main__":
    main()

