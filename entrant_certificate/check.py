"""Check ICML one-loss optimum certificates using only integer arithmetic."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from csv import DictReader, DictWriter
from functools import lru_cache
from gzip import open as gzip_open
from itertools import combinations, permutations
from json import load
from pathlib import Path

import numpy as np


TAGS = tuple(
    f"{family}_{size}"
    for family in ("cellular_iid", "cellular_ood", "chemical_combo",
                   "chemical_single", "genetic_combo", "genetic_single")
    for size in (100, 5000)
)
SPACES = ("simplex", "near")
LISTS = tuple((policy, mode) for policy in ("addition", "both") for mode in ("shared", "separate"))
EXPECTED = {
    ("simplex", "addition", "shared"): 404, ("simplex", "addition", "separate"): 364,
    ("simplex", "both", "shared"): 365, ("simplex", "both", "separate"): 333,
    ("near", "addition", "shared"): 616, ("near", "addition", "separate"): 591,
    ("near", "both", "shared"): 580, ("near", "both", "separate"): 561,
}
FIELDS = ("tag", "space", "policy", "mode", "eligible", "one", "selected_pairs",
          "contexts", "singleton_exclusions", "integer_exclusions", "edges",
          "trace_nodes", "branches", "clique_leaves")


def require(check, message):
    if not check:
        raise ValueError(message)


def vertices(bits):
    while bits:
        vertex = bits & -bits
        yield vertex.bit_length() - 1
        bits ^= vertex


def raw_ranks(path, tag):
    """Recover the case-by-criterion weak orders from the public ranking CSV."""
    cases = defaultdict(dict)
    methods = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = DictReader(stream)
        criteria = [name for name in reader.fieldnames if name.startswith("Rank_")]
        if not criteria:
            raise ValueError(f"{tag}: no ranking criteria")
        for row in reader:
            key = row["DataSet"], row["op"]
            method = row["method"]
            if method in cases[key]:
                raise ValueError(f"{tag}: duplicate case and method {key}, {method}")
            ranks = tuple(int(row[name]) for name in criteria)
            if min(ranks) < 1:
                raise ValueError(f"{tag}: invalid rank {ranks}")
            cases[key][method] = ranks
            methods.add(method)

    # Clean the public views as specified before recomputing any ranks.
    complete = [case for case in cases.values() if case.keys() == methods]
    if tag.startswith("genetic"):
        methods.remove("CPA")
    names = sorted(methods)
    ranks = np.asarray(
        [[case[method] for method in names] for case in complete], dtype=np.int64
    ).transpose(0, 2, 1)
    return ranks, names, len(cases) - len(complete)


def rerank(ranks):
    """For each roster, sum competition ranks over the surviving cases."""
    methods = ranks.shape[2]
    result = []
    for leave in range(-1, methods):
        roster = [j for j in range(methods) if j != leave]
        # The withdrawn row's own rank is unused; every live rank has this formula.
        total = 1 + (ranks[..., None] > ranks[:, :, None, roster]).sum(axis=-1)
        result.append(total.sum(axis=0))
    return np.asarray(result)


def transform(values, domain):
    """Represent the coefficient row in coordinates on the ordinary simplex."""
    if domain == "simplex":
        return values
    criteria = values.shape[-1]
    return criteria * values + 3 * values.sum(axis=-1, keepdims=True)


def singleton_possible(qualifies, loss, names, pairs):
    """Check one claim, using exact axes and two-axis threshold boundaries."""
    # loss is the nonnegative target (minus the post-release rank lead).
    possible = ((qualifies >= 0)[None, :, :] & (loss >= 0)).any(axis=-1)
    for j in range(qualifies.shape[-1]):
        for k in range(qualifies.shape[-1]):
            qp, qn = qualifies[:, j], qualifies[:, k]
            crossing = (qp > 0) & (qn < 0)
            value = loss[:, :, k] * qp - loss[:, :, j] * qn
            possible |= crossing[None, :] & (value >= 0)
    for index, (a, b) in enumerate(pairs):
        possible[a + 1, index] = False
        possible[b + 1, index] = False
    if possible.shape != (len(names) + 1, len(pairs)):
        raise RuntimeError("Unexpected roster-screen shape")
    return possible


def view_model(ranks, names, space):
    n, g, m = ranks.shape
    candidates = np.asarray(list(permutations(range(m), 2)))
    a, b = candidates.T
    totals = rerank(ranks)
    gaps = (totals[:, :, b] - totals[:, :, a]).transpose(0, 2, 1)
    qualify = transform(4 * gaps[0] - n, space)
    eligible = qualify.max(axis=1) >= 0
    pairs = candidates[eligible].tolist()
    qualify = qualify[eligible]
    gaps = gaps[:, eligible, :]
    effect = -(ranks[:, :, a[eligible]] > ranks[:, :, b[eligible]]).sum(axis=0).T
    loss = transform(-gaps - effect[None, :, :], space)
    limit = max(int(np.abs(qualify).max()), int(np.abs(loss).max()))
    require(2 * limit**2 <= np.iinfo(np.int64).max, "Singleton products exceed int64")
    singleton = singleton_possible(qualify, loss, names, pairs)

    @lru_cache(None)
    def cuts(p, q):
        a, b = pairs[p]
        c, d = pairs[q]
        endpoints = ranks[:, :, [a, b, c, d]]
        beats = endpoints[..., None] < endpoints[:, :, None, :]
        first = beats[..., 1].astype(np.int8) - beats[..., 0]
        second = beats[..., 3].astype(np.int8) - beats[..., 2]
        first_min = first.min(axis=-1, keepdims=True)
        second_min = second.min(axis=-1, keepdims=True)
        x = first == first_min
        y = second == second_min
        # For a fixed weak order each gap can vary by at most one. A cell
        # without a joint minimum can penalize either coordinate by one.
        splits = (~(x & y).any(axis=-1)).sum(axis=0)
        minimums = np.stack((first_min[:, :, 0], second_min[:, :, 0]), axis=-1).sum(axis=0)
        return minimums, splits

    return pairs, (gaps, effect, qualify, loss, singleton, cuts, n, g, m)


def nonedge_contexts(picked, pairs, model, space, policy, mode):
    gaps, effect, qualify, loss, singleton, cuts, n, g, m = model
    for p, q in combinations(picked, 2):
        endpoints = set(pairs[p] + pairs[q])
        for drop in (-1, *[i for i in range(m) if policy == "both" and i not in endpoints]):
            row = drop + 1
            if not (singleton[row, p] and singleton[row, q]):
                yield (p, q, drop), None
                continue
            forms = [qualify[p], qualify[q], loss[row, p], loss[row, q]]
            if mode == "shared":
                minimums, splits = cuts(p, q)
                summed = transform(-gaps[row, p] - gaps[row, q] - minimums.sum(axis=1) - splits, space)
                forms.append(summed)
            yield (p, q, drop), np.stack(forms)


def separates(forms, coeffs):
    return (
        len(coeffs) == len(forms)
        and all(type(k) is int and k >= 0 for k in coeffs)
        and all(sum(k * int(a) for k, a in zip(coeffs, column)) < 0 for column in forms.T)
    )


def check_lower(picked, table, pairs, model, space, policy, mode):
    expected = iter(table)
    counters = Counter(selected_pairs=len(picked) * (len(picked) - 1) // 2)
    for context, forms in nonedge_contexts(picked, pairs, model, space, policy, mode):
        counters["contexts"] += 1
        if forms is None:
            counters["singleton_exclusions"] += 1
            continue
        certificate = next(expected, None)
        require(certificate is not None and tuple(certificate[:3]) == context,
                f"Missing certificate for selected context {context}")
        require(separates(forms, certificate[3:]), f"Invalid integer separation in {context}")
        counters["integer_exclusions"] += 1
    require(next(expected, None) is None, "Unexpected extra exclusion certificate")
    return counters


def check_edge(witness, pairs, model, space, policy, mode):
    p, q, drop, weight, sums = witness
    gaps, effect, qualify, loss, singleton, cuts, n, g, m = model
    require(type(p) is int and type(q) is int and 0 <= p < q < len(pairs),
            "Invalid witness pair")
    require(type(drop) is int and -1 <= drop < m and drop not in pairs[p] + pairs[q],
            "A claimed endpoint was withdrawn")
    require(policy == "both" or drop == -1, "Withdrawal in an entry-only witness")
    require(len(weight) == g and all(type(w) is int and w >= 0 for w in weight),
            "Invalid witness weights")
    total = sum(weight)
    require(total > 0 and (space == "simplex" or 4 * g * min(weight) >= 3 * total),
            "Weights outside the declared domain")

    if mode == "separate":
        require(sums is None, "Separate witness should use the two independently worst positions")
        changes = np.stack((effect[p], effect[q]), axis=-1).tolist()
    elif sums is None:
        require(drop >= 0, "A shared no-change witness cannot lose a qualifying lead")
        changes = [[0, 0] for _ in range(g)]
    else:
        require(len(sums) == g and all(
            len(row) == 2 and all(type(value) is int for value in row) for row in sums
        ), "Nonintegral or malformed entrant contributions")
        minimums, splits = cuts(p, q)
        for (x, y), (lo_x, lo_y), count in zip(sums, minimums.tolist(), splits.tolist()):
            step = x - lo_x
            require(0 <= step <= count and y - lo_y == count - step,
                    f"No shared entrant can attain supplied minimum-frontier point {(x, y)}")
        changes = sums

    for j, direction in enumerate((p, q)):
        old = sum(w * int(x) for w, x in zip(weight, gaps[0, direction]))
        new = sum(w * (int(x) + change[j])
                  for w, x, change in zip(weight, gaps[drop + 1, direction], changes))
        require(4 * old >= n * total and new <= 0, "Edge witness fails a lead inequality")
    return p, q


def check_upper(size, edges, target, trace):
    adjacent = [0] * size
    for p, q in edges:
        adjacent[p] |= 1 << q
        adjacent[q] |= 1 << p
    seen = set()

    @lru_cache(None)
    def check(node_id, left, needed):
        require(type(node_id) is int and 0 <= node_id < len(trace), "Invalid trace reference")
        seen.add(node_id)
        forced, opcode, *args = trace[node_id]
        for v in forced:
            require(type(v) is int and 0 <= v < size and left & (1 << v),
                    "Forced vertex is absent from this branch")
            neighbors = left & adjacent[v]
            require(neighbors.bit_count() <= 1, "Forced vertex is not isolated or a leaf")
            left &= ~(neighbors | (1 << v))
            needed -= 1
        require(needed > 0, "Proof attempted to rule out an empty independent set")
        if opcode == 0:
            require(not args and left.bit_count() < needed, "Invalid counting leaf")
            return
        if opcode == 1:
            cliques, = args
            require(len(cliques) < needed, "Clique cover does not certify this bound")
            still = left
            for clique in cliques:
                require(bool(clique), "Empty proof clique")
                group = 0
                for v in clique:
                    require(type(v) is int and 0 <= v < size and still & (1 << v),
                            "Clique does not partition remaining vertices")
                    require((group & ~adjacent[v]) == 0, "Missing edge in upper-bound clique")
                    group |= 1 << v
                    still ^= 1 << v
            require(still == 0, "Clique proof did not cover this branch")
            return
        require(opcode == 2, "Unknown upper-bound operation")
        vertex, include, exclude = args
        require(type(vertex) is int and 0 <= vertex < size and left & (1 << vertex),
                "Branch vertex is absent")
        require(include < node_id and exclude < node_id, "Upper proof references a future node")
        rest = left ^ (1 << vertex)
        check(include, rest & ~adjacent[vertex], needed - 1)
        check(exclude, rest, needed)

    check(len(trace) - 1, (1 << size) - 1, target)
    require(len(seen) == len(trace), "Unused nodes in branch trace")


def verify_record(record, tag, space, ranks, names):
    pairs, model = view_model(ranks, names, space)
    require((record["tag"], record["space"], record["names"], record["directions"]) ==
            (tag, space, names, pairs), "Direction universe differs from raw rankings")
    require(len(record["lists"]) == len(LISTS), "Incorrect certificate list count")
    witnesses = record["witnesses"]
    used = set()
    for item, (policy, mode) in zip(record["lists"], LISTS):
        require((item["policy"], item["mode"]) == (policy, mode), "Wrong certificate policy or mode")
        picked = item["selected"]
        require(picked == sorted(set(picked)) and
                all(type(i) is int and 0 <= i < len(pairs) for i in picked), "Invalid selected IDs")
        stats = check_lower(picked, item["exclude"], pairs, model, space, policy, mode)
        edges = set()
        for ref in item["edges"]:
            require(type(ref) is int and 0 <= ref < len(witnesses), "Unknown witness reference")
            used.add(ref)
            edge = check_edge(witnesses[ref], pairs, model, space, policy, mode)
            require(edge not in edges, "Repeated proof edge")
            edges.add(edge)
        trace = item["upper"]
        check_upper(len(pairs), edges, len(picked) + 1, trace)
        row = dict(tag=tag, space=space, policy=policy, mode=mode, eligible=len(pairs),
                   one=len(picked), edges=len(edges), trace_nodes=len(trace),
                   branches=sum(row[1] == 2 for row in trace),
                   clique_leaves=sum(row[1] == 1 for row in trace), **stats)
        print(",".join(str(row[key]) for key in FIELDS), flush=True)
        yield row
    require(len(used) == len(witnesses), "Unused edge witnesses")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--proofs", type=Path, default=Path(__file__).resolve().parent / "certificates")
    parser.add_argument("--tags", nargs="+", choices=TAGS, default=TAGS)
    parser.add_argument("--spaces", nargs="+", choices=SPACES, default=SPACES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    require(len(set(args.tags)) == len(args.tags) and len(set(args.spaces)) == len(args.spaces),
            "A requested view or weight domain is repeated")
    rows = []
    for tag in args.tags:
        base, count = tag.rsplit("_", 1)
        ranks, names, _ = raw_ranks(args.inputs / f"{base}_performance_top{count}.csv", tag)
        for space in args.spaces:
            with gzip_open(args.proofs / f"{tag}.{space}.json.gz", "rt", encoding="utf-8") as source:
                record = load(source)
            rows.extend(verify_record(record, tag, space, ranks, names))

    if tuple(args.tags) == TAGS and tuple(args.spaces) == SPACES:
        totals = Counter()
        for row in rows:
            totals[row["space"], row["policy"], row["mode"]] += row["one"]
        require(totals == EXPECTED, "Certified totals disagree with the ICML results")
        print(f"All {len(rows)} optima verified", flush=True)
    if args.output is not None:
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            table = DictWriter(stream, fieldnames=FIELDS)
            table.writeheader()
            table.writerows(rows)


if __name__ == "__main__":
    main()
