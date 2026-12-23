"""One-exit / one-entrant one-correction graphs with exact homogeneous weights."""
import argparse
from collections import defaultdict
from gzip import GzipFile
from itertools import combinations, permutations, product
import json
from math import gcd
from pathlib import Path
from time import monotonic

import numpy as np

from core import domain, matrix
from data import wei
from joint import clip
from one_correction import maxind


POINTS = tuple(product(range(-1, 2), repeat=2))


def pareto(points):
    result = []
    y_best = float("inf")
    for x, y in sorted(set(points)):
        if y < y_best:
            result.append((x, y))
            y_best = y
    return result


TYPES = tuple(
    pareto([v for i, v in enumerate(POINTS) if (mask >> i) & 1])
    for mask in range(1 << len(POINTS))
)


def cuts(ends):
    # ends has shape (cases, criteria, 4), in order a,b,c,d. At a cut
    # equal to an endpoint's value, only larger values gain one rank.
    return (ends[:, :, None, :] > ends[:, :, :, None]).astype(np.int8)


def profile(ranks, p, q):
    preceding = cuts(ranks[:, :, (*p, *q)])
    x = preceding[..., 1] - preceding[..., 0]
    y = preceding[..., 3] - preceding[..., 2]
    code = np.bitwise_or.reduce(1 << (3 * x.astype(np.int16) + y + 4), axis=2)
    # The all-zero entrant contribution is always feasible.
    code |= 1 << 4
    return code


def frontier(code):
    # A fixed order permits increments of only one sign in each gap.
    # A cut leaves a singleton or two minima separated by (1,-1).
    x0=y0=steps=0
    for mask,count in enumerate(np.bincount(code)):
        if not count:continue
        points=TYPES[mask]; x,y=points[0]
        assert len(points)==1 or points==[(x,y),(x+1,y-1)]
        x0+=int(count)*x; y0+=int(count)*y
        steps+=int(count)*(len(points)-1)
    return [(x0+k,y0-k) for k in range(steps+1)]


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def generating_simplex(g):
    mask = (1 << g) - 1
    return [(tuple(int(i == j) for j in range(g)), mask ^ (1 << i)) for i in range(g)]


def actual_weight(w, space):
    if space == "simplex":
        return w
    return tuple(len(w) * x + 3 * sum(w) for x in w)


def form(x, space):
    if space == "simplex":
        return tuple(map(int, x))
    g, total = len(x), 3 * int(sum(x))
    return tuple(g * int(a) + total for a in x)


def eligible_poly(base, f, idx):
    return clip(base, f, 1 << idx)


def two_halfspaces(poly, x, y, g, space):
    return clip(clip(poly, form(-x, space), 1 << (g + 2)), form(-y, space), 1 << (g + 3))


class Exhausted(Exception):
    pass

def certified(poly, x, y, fronts, space, stats, slacks, limit=256):
    # 'slacks' contains the two old 4*lead - n forms BEFORE the near transform.
    start=stats["boxes"]
    try:
        return search(poly, x, y, fronts, space, stats, limit)
    except Exhausted:
        from fractions import Fraction
        from sparse import pair_decision
        stats["fallbacks"]+=1
        assert space in ('simplex','near')
        rho=Fraction(1) if space=='simplex' else Fraction(1,4)
        cap=[len(v)-1 for v in fronts]
        X=[int(a)+v[0][0] for a,v in zip(x,fronts)]
        Y=[int(a)+v[0][1] for a,v in zip(y,fronts)]
        cert=pair_decision(*slacks,X,Y,cap,rho)
        if cert is None:return None
        w,k=cert
        return tuple(w),[f[i] for f,i in zip(fronts,k)]
    finally:
        used=stats["boxes"]-start
        stats["max_boxes"]=max(used,stats["max_boxes"])
        stats["root_only"]+=int(used==1)

def search(poly, x, y, fronts, space, stats, limit=None):
    start=stats["boxes"]
    g = len(x)
    x, y = tuple(map(int, x)), tuple(map(int, y))
    # The two clipped inequalities minimize the two contributions
    # independently over a box of allowable frontier indices.
    def visit(lows, highs):
        if limit is not None and stats["boxes"]-start>=limit:raise Exhausted
        stats["boxes"] += 1
        p = np.array([x[i] + fronts[i][lows[i]][0] for i in range(g)])
        q = np.array([y[i] + fronts[i][highs[i]][1] for i in range(g)])
        lp = two_halfspaces(poly, p, q, g, space)
        if not lp:
            return None

        # All points on a criterion frontier have the same coordinate sum.
        # This third bound gives the exact continuous relaxation on the box.
        if lows != highs:
            both=[-(x[j]+y[j]+sum(fronts[j][0])) for j in range(g)]
            lp=clip(lp,form(both,space),1<<(g+4))
            if not lp:return None

        for w, _ in lp:
            weight = actual_weight(w, space)
            p0 = dot(p.tolist(), weight)
            q0 = dot(q.tolist(), weight)
            # At these exact weights use residual first-gap slack to search
            # each criterion. This is only a witness heuristic.
            for order in (
                sorted(range(g), key=lambda i: weight[i], reverse=True),
                sorted(range(g), key=lambda i: weight[i]),
            ):
                ans = list(lows)
                xx, yy = p0, q0 + sum(
                    weight[i] * (fronts[i][lows[i]][1] - fronts[i][highs[i]][1]) for i in range(g)
                )
                for i in order:
                    if yy <= 0:
                        break
                    if weight[i] == 0:
                        continue
                    origin = fronts[i][lows[i]]
                    for k in range(highs[i], lows[i], -1):
                        end = fronts[i][k]
                        dx = weight[i] * (end[0] - origin[0])
                        if xx + dx <= 0:
                            xx += dx
                            yy += weight[i] * (end[1] - origin[1])
                            ans[i] = k
                            break
                if yy <= 0:
                    return tuple(map(int, weight)), [fronts[i][k] for i, k in enumerate(ans)]
        i = max(range(g), key=lambda i: highs[i] - lows[i])
        assert highs[i] > lows[i]
        mid = (highs[i] + lows[i]) // 2
        return visit(lows, highs[:i] + (mid,) + highs[i + 1:]) or visit(
            lows[:i] + (mid + 1,) + lows[i + 1:], highs
        )

    return visit((0,) * g, tuple(len(f) - 1 for f in fronts))


def run(tag, ranks, names, archived, space):
    started = monotonic()
    n, g, m = ranks.shape
    C = matrix(ranks)
    assert np.array_equal(C, np.load(f"bundle/results/{tag}.npz")["C"])
    W = domain(g, space)
    pairs = np.array(list(permutations(range(m), 2)))
    a, b = pairs.T
    contribution = (C[:, b, :] - C[:, a, :]).transpose(1, 2, 0)
    original = contribution.sum(axis=1)
    full = 4 * (original @ W.T) - n * W.sum(axis=1)
    eligible = full.max(axis=1) >= 0
    pairs, contribution, original, full = (v[eligible] for v in (pairs, contribution, original, full))
    adverse = -(ranks[:, :, pairs[:, 1]] < ranks[:, :, pairs[:, 0]]).sum(axis=0).T
    base = generating_simplex(g)
    originals = [eligible_poly(base, f.tolist(), g) for f in full]
    events = []
    risks = {key: {} for key in ("deletion", "addition", "both")}
    edges = {key: {} for key in risks}
    stats = defaultdict(int)
    stats["fallbacks"]=0

    for d in range(-1, m):
        survivor = original if d == -1 else original - contribution[:, d, :]
        live = np.all(pairs != d, axis=1)
        lists = []
        for extra, key in ((0, "deletion"), (1, "addition" if d == -1 else "both")):
            ids = set()
            if extra or d != -1:
                gaps = survivor + extra * adverse
                for i in np.flatnonzero(live & ((gaps @ W.T).min(axis=1) <= 0)):
                    lp = clip(originals[i], form(-gaps[i], space), 1 << (g + 1))
                    if lp:
                        risk = risks[key]
                        risk.setdefault(int(i), [d, actual_weight(lp[0][0], space)])
                        ids.add(int(i))
            lists.append(ids)
        if d != -1 and archived is not None:
            assert {(names[pairs[i][0]], names[pairs[i][1]]) for i in lists[0]} == archived[names[d]], (tag, space, d)
        events.append((d, survivor, *lists))

    # Both is the cap allowing no exit or one exit and at most one entrant.
    risks["both"].update(risks["addition"])
    contexts = defaultdict(list)
    for d, survivor, d_ids, a_ids in events:
        for p, q in combinations(sorted(a_ids), 2):
            contexts[p, q].append((d, survivor))
        for p, q in combinations(sorted(d_ids), 2):
            if (p, q) in edges["deletion"]:
                continue
            lp = eligible_poly(originals[p], full[q].tolist(), g + 1)
            region = two_halfspaces(lp, survivor[p], survivor[q], g, space)
            if region:
                edges["deletion"][p, q] = [d, actual_weight(region[0][0], space), None]
    for (p, q), options in contexts.items():
        # Addition-only is evaluated first when admissible. A coupled-cap
        # witness can then end the later exit cases without masking this result.
        assert all(d != -1 for d, _ in options[1:])
        lp = eligible_poly(originals[p], full[q].tolist(), g + 1)
        if not lp:
            continue
        front = None
        for d, survivor in options:
            if d != -1 and (p, q) in edges["both"]:
                break
            if d != -1 and (p, q) in edges["deletion"]:
                # This edge needs no entrant. The deletion witness is added below.
                break
            vx, vy = survivor[p], survivor[q]
            if not two_halfspaces(lp, vx + adverse[p], vy + adverse[q], g, space):
                continue
            if front is None:
                codes = profile(ranks, pairs[p], pairs[q])
                front = [frontier(codes[:, j]) for j in range(g)]
                assert all(f[0][0] == u and f[-1][1] == v for f, u, v in zip(front, adverse[p], adverse[q]))
                stats["profiles"] += 1
            stats["searches"] += 1
            slacks = [(4*original[i]-n).tolist() for i in (p,q)]
            result = certified(lp, vx, vy, front, space, stats, slacks)
            if result is None:
                continue
            w, sums = result
            assert all(4 * dot(w, original[i].tolist()) >= n * sum(w) for i in (p, q))
            assert dot(w, [int(x) + px for x, (px, _) in zip(vx, sums)]) <= 0
            assert dot(w, [int(y) + py for y, (_, py) in zip(vy, sums)]) <= 0
            witness = [d, w, sums]
            if d == -1:
                edges["addition"][p, q] = witness
            edges["both"][p, q] = witness
    for key, witness in edges["deletion"].items():
        edges["both"].setdefault(key, witness)
    assert risks["deletion"].keys() <= risks["both"].keys()
    assert edges["addition"].keys() <= edges["both"].keys()
    print(tag, space, "graph", dict(stats), round(monotonic() - started, 1), flush=True)
    results = {}
    for key in risks:
        assert all(p in risks[key] and q in risks[key] for p, q in edges[key])
        chosen, greedy, nodes = maxind(len(pairs), sorted(edges[key]))
        assert not set(edges[key]) & set(combinations(chosen, 2))
        results[key] = {
            "eligible": len(pairs),
            "zero": len(pairs) - len(risks[key]),
            "one": len(chosen),
            "greedy": greedy,
            "edges": len(edges[key]),
            "nodes": nodes,
        }
        print(tag, space, key, results[key], flush=True)
        results[key]["witnesses"] = [[*pq, *w] for pq, w in sorted(edges[key].items())]
        results[key]["risky"] = [[i, *w] for i, w in sorted(risks[key].items())]
        results[key]["chosen"] = chosen
    assert results["both"]["one"] <= min(results["addition"]["one"], results["deletion"]["one"])
    return dict(tag=tag, space=space, names=names, pairs=pairs.tolist(), results=results, stats=stats)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--tags", nargs="*")
    arg.add_argument("--spaces", nargs="+", choices=("simplex", "near"), default=["simplex", "near"])
    arg.add_argument("--skip-archive", action="store_true")
    args = arg.parse_args()
    archived = defaultdict(dict)
    if not args.skip_archive:
        for event in json.loads(Path("bundle/results/joint.json").read_text()):
            if event["d"] == 1:
                archived[event["tag"], event["space"]][event["drop"]] = {
                    tuple(p) for p in event["directions"]
                }
    for tag, ranks, names, *_ in wei():
        if args.tags is not None and tag not in args.tags:
            continue
        for space in args.spaces:
            result = run(tag, ranks, names, archived.get((tag, space)), space)
            out = Path(__file__).resolve().parent / f"{tag}.{space}.json.gz"
            with out.open("wb") as stream, GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as encoded:
                encoded.write(json.dumps(result, separators=(",", ":")).encode())

