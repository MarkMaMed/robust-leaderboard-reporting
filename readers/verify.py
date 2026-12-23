"""Verify across-reader certificates from the public rank columns."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import gzip
from itertools import combinations, permutations, product
import json
from math import gcd
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


FAMILIES = (
    "cellular_iid", "cellular_ood", "chemical_combo", "chemical_single",
    "genetic_combo", "genetic_single",
)
VIEWS = tuple(f"{family}_{size}" for family in FAMILIES for size in (100, 5000))
SETTINGS = tuple(product(("simplex", "near"), ("addition", "both")))
FIELDS = (
    "view", "space", "update", "eligible", "reader_edges", "union_edges",
    "independent_edges", "reader_length", "union_length", "independent_length",
    "union_on_stored", "keep", "contexts", "corners", "nodes", "splits",
)
MAX_JSON_INT = 2**63 - 1


class InvalidCertificate(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise InvalidCertificate(message)


def integer(value, low, high, label):
    require(type(value) is int and low <= value <= high,
            f"{label}: expected integer in [{low}, {high}]")
    return value


def array(value, size, label):
    require(type(value) is list and (size is None or len(value) == size),
            f"{label}: malformed list")
    return value


def integers(value, size, low, high, label):
    return tuple(integer(x, low, high, label) for x in array(value, size, label))


def keys(value, required, label):
    require(type(value) is dict and set(value) == set(required), f"{label}: unexpected keys")


def index_edge(row, n, label):
    u, v = integers(row, 2, 0, n - 1, label)
    require(u < v, f"{label}: edge endpoints must be increasing and distinct")
    return u, v


def edges(value, n, label):
    result = set()
    for row in array(value, None, label):
        edge = index_edge(row, n, label)
        require(edge not in result, f"{label}: duplicate edge {edge}")
        result.add(edge)
    return result


def selection(value, n, conflicts, label, allowed=None):
    result = integers(value, None, 0, n - 1, label)
    chosen = set(result)
    require(len(result) == len(chosen), f"{label}: duplicate selected vertex")
    if allowed is not None:
        require(chosen <= allowed, f"{label}: selected vertex outside the archived list")
    require(all(edge not in conflicts for edge in combinations(sorted(chosen), 2)),
            f"{label}: selected list contains a conflict")
    return result


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def reject_number(_):
    raise InvalidCertificate("JSON floating-point literals and non-finite constants are forbidden")


def json_integer(token):
    require(len(token) <= 20, "out-of-range JSON integer")
    return integer(int(token), -MAX_JSON_INT, MAX_JSON_INT, "JSON number")


def load(path):
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream, parse_int=json_integer, parse_float=reject_number,
                             parse_constant=reject_number, object_pairs_hook=unique_object)
    except (ValueError, OSError, EOFError) as exc:
        raise InvalidCertificate(f"{path}: {exc}") from exc


def dot(first, second):
    return sum(x * y for x, y in zip(first, second))


def read_ranks(root, tag):
    family, size = tag.rsplit("_", 1)
    table = pd.read_csv(root / f"{family}_performance_top{size}.csv")
    criteria = [column for column in table.columns if column.startswith("Rank_")]
    case = ["DataSet", "op"]
    roster = sorted(set(table["method"]))
    require(1 <= len(criteria) <= 6 and 1 <= len(roster) <= 32, f"{tag}: unexpected dimensions")
    require(not table[case + ["method"] + criteria].isna().any().any(), f"{tag}: missing rank or key")
    require(not table.duplicated(case + ["method"]).any(), f"{tag}: repeated case/method")
    grouped = table.groupby(case, sort=False)
    require(np.array_equal(table[criteria].to_numpy(), grouped[criteria].rank(method="min").to_numpy()),
            f"{tag}: expected original competition ranks")
    complete = table.loc[grouped["method"].transform("size").eq(len(roster))]
    complete = complete.sort_values(case + ["method"])
    require(len(complete) > 0, f"{tag}: no complete rows")
    require((complete["method"].to_numpy().reshape(-1, len(roster)) == roster).all(),
            f"{tag}: complete-roster ordering mismatch")
    raw = complete[criteria].to_numpy(dtype=np.int16).reshape(-1, len(roster), len(criteria))
    raw = raw.transpose(0, 2, 1)
    if family.startswith("genetic"):
        require(len(complete) == len(table) and "CPA" in roster, f"{tag}: unexpected genetic roster")
        raw = np.delete(raw, roster.index("CPA"), axis=2)
        roster.remove("CPA")
    return raw, roster


def qualification(gap, n, space):
    g = len(gap)
    generators = [tuple((g * (i == j) + 3) if space == "near" else int(i == j)
                        for i in range(g)) for j in range(g)]
    slack = [4 * dot(w, gap) - n * sum(w) for w in generators]
    corners = [w for w, s in zip(generators, slack) if s >= 0]
    for i, j in product(range(g), repeat=2):
        if slack[i] > 0 > slack[j]:
            w = tuple(slack[i] * y - slack[j] * x for x, y in zip(generators[i], generators[j]))
            divisor = gcd(*w)
            corners.append(tuple(value // divisor for value in w))
    return tuple(dict.fromkeys(corners))


def weight(row, gap, n, space, limit, label):
    g = len(gap)
    w = integers(row, g, 0, limit, label)
    total = sum(w)
    require(total > 0, f"{label}: zero weight")
    require(space == "simplex" or 4 * g * min(w) >= 3 * total,
            f"{label}: outside the near-equal domain")
    require(4 * dot(w, gap) >= n * total, f"{label}: original comparison does not qualify")
    return w


def exclude(x, y, cap, upper, lower):
    """Prove that x*k <= upper and y*k >= lower have no integer point."""
    grouped = defaultdict(int)
    for a, b, c in zip(x, y, cap):
        if not c:
            continue
        if a and b:
            grouped[a, b] += c
        elif b:
            lower -= b * c
    if not grouped:
        return upper < 0 or lower > 0
    a, b = zip(*grouped)

    def reject(box, u, v):
        if u < 0 or v > dot(b, box):
            return True
        if v <= 0:
            return False
        active = [i for i, capacity in enumerate(box) if capacity]
        gx = gcd(*(a[i] for i in active))
        gy = gcd(*(b[i] for i in active))
        u -= u % gx
        v += (-v) % gy
        for alpha, beta in zip(b, a):
            if alpha * u - beta * v < sum(min(0, alpha * s - beta * t) * c
                                          for s, t, c in zip(a, b, box)):
                return True
        i = min(active, key=box.__getitem__)
        midpoint = box[i] // 2 + 1
        left, right = list(box), list(box)
        left[i] = midpoint - 1
        right[i] -= midpoint
        return reject(left, u, v) and reject(right, u - midpoint * a[i], v - midpoint * b[i])

    return reject(list(grouped.values()), upper, lower)


def cut_tables(max_rank):
    """Enumerate actual rank labels for all endpoint patterns, including ties."""
    a, b, c, d = ranks = np.indices((max_rank + 1,) * 4, dtype=np.int8)
    best_x = np.zeros_like(a)
    best_y = np.zeros_like(a)
    first = np.zeros_like(a)
    second = np.zeros_like(a)
    for cut in ranks:
        x = (cut < b).astype(np.int8) - (cut < a)
        y = (cut < d).astype(np.int8) - (cut < c)
        prefer_first = 3 * x + y < best_x
        prefer_second = x + 3 * y < best_y
        np.copyto(best_x, 3 * x + y, where=prefer_first)
        np.copyto(best_y, x + 3 * y, where=prefer_second)
        np.copyto(first, cut, where=prefer_first)
        np.copyto(second, cut, where=prefer_second)
    return first, second


class CutProfile:
    def __init__(self, raw, endpoints, tables):
        self.ends = tuple(raw[:, :, i] for i in endpoints)
        self.first, self.second = (table[self.ends] for table in tables)
        self.trade = self.first != self.second
        self.cap = self.trade.sum(axis=0).tolist()
        self.ranks = None
        self.effects = {}

    def replay(self, steps):
        if steps in self.effects:
            return self.effects[steps]
        if self.ranks is None:
            self.ranks = np.cumsum(self.trade, axis=0, dtype=np.int32)
        use_second = self.trade & (self.ranks <= steps)
        cuts = np.where(use_second, self.second, self.first)
        a, b, c, d = [(cuts < end).sum(axis=0) for end in self.ends]
        effect = ((b - a).tolist(), (d - c).tolist())
        self.effects[steps] = effect
        return effect


def bound(executable, n, conflicts, chosen, label):
    lines = [f"{n} {len(conflicts)} {len(chosen)}"]
    lines.extend(f"{u} {v}" for u, v in sorted(conflicts))
    lines.append(" ".join(map(str, chosen)))
    result = subprocess.run([str(executable)], input="\n".join(lines) + "\n",
                            text=True, capture_output=True)
    answer = result.stdout.split()
    require(result.returncode == 0 and len(answer) == 2 and answer[0] == str(len(chosen)),
            f"{label}: independent upper bound failed ({result.stdout.strip()}, {result.stderr.strip()})")


@dataclass
class Graph:
    space: str
    policy: str
    candidates: set
    union: dict
    row: dict


def parse_witness(row, vertices, m, n, space, gaps, capacity_limit, label):
    u, v, d, x, y, k = array(row, 6, label)
    edge = index_edge([u, v], len(vertices), label)
    integer(d, -1, m - 1, f"{label} departure")
    require(d not in vertices[u] + vertices[v], f"{label}: departure removes an endpoint")
    g = len(gaps[u])
    # Before GCD reduction a crossing is a sum of two domain generators
    # scaled by their old qualification slacks. This bound also admits rescalings.
    limit = 2 * g * (g + 3)**2 * n * (4 * m + 1)
    x = weight(x, gaps[u], n, space, limit, f"{label} first weight")
    y = weight(y, gaps[v], n, space, limit, f"{label} second weight")
    k = integers(k, g, 0, capacity_limit, f"{label} step counts")
    return edge, d, x, y, k


def checked_witness(witness, profile, pre_insert, weakened, label):
    _, x, y, steps = witness
    require(all(k <= c for k, c in zip(steps, profile.cap)), f"{label}: steps exceed capacity")
    dx, dy = profile.replay(steps)
    first_floor, second_floor = weakened
    new_x = [a + b for a, b in zip(pre_insert[0], dx)]
    new_y = [a + b for a, b in zip(pre_insert[1], dy)]
    require(new_x == [a + k for a, k in zip(first_floor, steps)]
            and new_y == [a + c - k for a, c, k in zip(second_floor, profile.cap, steps)],
            f"{label}: explicit rank cuts disagree with the frontier")
    require(dot(x, new_x) <= 0 and dot(y, new_y) <= 0,
            f"{label}: explicit rank cuts do not defeat both comparisons")


def read_graph(output, bound_exe, name, space, policy, roster, raw, vertices,
               gaps, eligible, archived):
    label = f"{name}.{space}.{policy}"
    rec = load(output / f"{label}.json.gz")
    keys(rec, ("summary", "pairs", "union", "separate", "union_list", "separate_list", "keep"), label)
    size = len(vertices)
    m = len(roster)
    require(tuple(integers(row, 2, 0, m - 1, label + " pairs")
                  for row in array(rec["pairs"], size, label + " pairs")) == vertices,
            f"{label}: incorrect eligible comparison order")
    candidates = {edge for edge, drops in eligible.items() if policy == "both" or -1 in drops}
    require(edges(rec["separate"], size, f"{label} separate") == candidates,
            f"{label}: reconstructed separate-position graph differs")
    union = {}
    for witness in array(rec["union"], None, label + " union"):
        edge, d, x, y, k = parse_witness(witness, vertices, m, len(raw), space,
                                         gaps, len(raw), label)
        require(edge not in union and edge in candidates, f"{label}: duplicate or ineligible union edge {edge}")
        require(d in eligible[edge] and (policy == "both" or d == -1),
                f"{label}: invalid departure for {edge}")
        union[edge] = d, x, y, k

    reference = archived["results"][policy]
    one_reader_edges = set()
    for witness in array(reference["witnesses"], None, label + " archived witnesses"):
        u, v, *_ = array(witness, 5, label + " archived witness")
        edge = index_edge([u, v], size, label + " archived witness")
        require(edge not in one_reader_edges, f"{label}: duplicate archived edge")
        one_reader_edges.add(edge)
    require(one_reader_edges <= union.keys(), f"{label}: archived edge missing from union graph")
    require(integer(reference["edges"], 0, size**2, label) == len(one_reader_edges),
            f"{label}: archived edge count differs")
    original = selection(reference["chosen"], size, one_reader_edges, label + " archived list")
    require(integer(reference["one"], 0, size, label) == len(original),
            f"{label}: archived list length differs")
    union_list = selection(rec["union_list"], size, union, label + " union list")
    separate_list = selection(rec["separate_list"], size, candidates, label + " separate list")
    keep = selection(rec["keep"], size, union, label + " keep", set(original))
    induced = {edge for edge in combinations(sorted(original), 2) if edge in union}
    compact = {orig: dense for dense, orig in enumerate(sorted(original))}
    bound(bound_exe, size, one_reader_edges, original, label + " archived list")
    bound(bound_exe, size, union, union_list, label + " union list")
    bound(bound_exe, size, candidates, separate_list, label + " separate list")
    bound(bound_exe, len(original), {(compact[u], compact[v]) for u, v in induced},
          [compact[u] for u in keep], label + " keep")
    contexts = sum(sum(d <= union[edge][0] for d in eligible[edge])
                   if edge in union else len(eligible[edge])
                   for edge in candidates) if policy == "both" else len(candidates)
    row = dict(view=name, space=space, update=policy, eligible=size,
               reader_edges=len(one_reader_edges), union_edges=len(union),
               independent_edges=len(candidates), reader_length=len(original),
               union_length=len(union_list), independent_length=len(separate_list),
               union_on_stored=len(induced), keep=len(keep), contexts=contexts)
    keys(rec["summary"], FIELDS, label + " summary")
    for field in FIELDS[:3]:
        require(rec["summary"][field] == row[field], f"{label}: summary identity mismatch")
    for field in FIELDS[3:]:
        value = integer(rec["summary"][field], 0, MAX_JSON_INT, f"{label} {field}")
        if field in row:
            require(value == row[field], f"{label}: incorrect summary {field} (expected {row[field]}, got {value})")
        row[field] = value
    return Graph(space, policy, candidates, union, row)

def verify_view(task):
    bundle, inputs, output, bound_exe, name = task
    raw, roster = read_ranks(inputs, name)
    n, g, m = raw.shape
    require(n < 2**31, f"{name}: cut count outside int32")
    preceding = np.stack([(raw > raw[:, :, [method]]).sum(axis=0) for method in range(m)])
    before = preceding.sum(axis=0)
    by_edge = defaultdict(list)
    rows = []
    for space in ("simplex", "near"):
        vertices, gaps, corners = [], [], []
        for a, b in permutations(range(m), 2):
            gap = (before[:, b] - before[:, a]).tolist()
            feasible = qualification(gap, n, space)
            if feasible:
                vertices.append((a, b))
                gaps.append(gap)
                corners.append(feasible)
        vertices = tuple(vertices)
        archived = load(bundle / "entrant" / f"{name}.{space}.json.gz")
        require(archived["tag"] == name and archived["space"] == space and archived["names"] == roster,
                f"{name}.{space}: reference roster or identity mismatch")
        require(tuple(integers(p, 2, 0, m - 1, f"{name}.{space} archived pairs")
                      for p in array(archived["pairs"], len(vertices), f"{name}.{space} archived pairs"))
                == vertices, f"{name}.{space}: archived comparison order differs")
        eligible = defaultdict(list)
        post, floors, risky = {}, {}, {}
        for d in range(-1, m):
            surviving = before - (preceding[d] if d != -1 else 0)
            post[d] = [(surviving[:, b] - surviving[:, a]).tolist() for a, b in vertices]
            floors[d] = [(np.asarray(gap) - preceding[b, :, a]).tolist()
                         for (a, b), gap in zip(vertices, post[d])]
            risky[d] = {i: tuple(w for w in corners[i] if dot(w, floor) <= 0)
                        for i, floor in enumerate(floors[d]) if d not in vertices[i]}
            active = [i for i, weights in risky[d].items() if weights]
            for edge in combinations(active, 2):
                eligible[edge].append(d)
        for policy in ("addition", "both"):
            graph = read_graph(output, bound_exe, name, space, policy, roster,
                               raw, vertices, gaps, eligible, archived)
            rows.append(graph.row)
            for u, v in graph.candidates:
                by_edge[vertices[u] + vertices[v]].append(
                    (graph, u, v, eligible[u, v], post, floors, risky))
    tables = cut_tables(int(raw.max()))
    checked = omitted = excluded = 0
    for ends, checks in by_edge.items():
        profile = CutProfile(raw, ends, tables)
        for graph, u, v, drops, post, floors, risky in checks:
            edge = u, v
            label = f"{name}.{graph.space}.{graph.policy} edge {edge}"
            if edge in graph.union:
                d, x, y, k = graph.union[edge]
                checked_witness((d, x, y, k), profile, (post[d][u], post[d][v]),
                                (floors[d][u], floors[d][v]), label)
                checked += 1
                continue
            omitted += 1
            for d in drops:
                if graph.policy == "addition" and d != -1:
                    continue
                excluded += 1
                for x, y in product(risky[d][u], risky[d][v]):
                    upper = -dot(x, floors[d][u])
                    lower = dot(y, floors[d][v]) + dot(y, profile.cap)
                    require(exclude(x, y, profile.cap, upper, lower),
                            f"{label}: an omitted edge has a feasible update (departure {d})")
    return name, rows, (checked, omitted, excluded)


def check_csv(path, fields, expected, ids):
    try:
        actual = {}
        with path.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            require(reader.fieldnames == list(fields), f"{path}: CSV columns differ")
            for row in reader:
                key = tuple(row[field] for field in ids)
                require(key not in actual, f"{path}: repeated CSV key {key}")
                require(None not in row and all(row[f] is not None for f in fields),
                        f"{path}: malformed CSV row")
                actual[key] = row
        require(set(actual) == set(expected), f"{path}: CSV keys differ")
        for key, row in expected.items():
            for field in fields:
                require(actual[key][field] == str(row[field]), f"{path}: {key} {field} differs")
    except (ValueError, OSError) as exc:
        raise InvalidCertificate(f"{path}: {exc}") from exc


def check_tables(bundle, output, records):
    views = {(r["view"], r["space"], r["update"]): r for r in records}
    totals = {(space, policy): dict(space=space, update=policy, **{
        field: sum(views[tag, space, policy][field] for tag in VIEWS)
        for field in FIELDS[3:]
    }) for space, policy in SETTINGS}
    for directory in (bundle / "readers", output):
        check_csv(directory / "views.csv", FIELDS, views, FIELDS[:3])
        check_csv(directory / "totals.csv", FIELDS[1:], totals, FIELDS[1:3])
    require(totals["simplex", "both"]["union_length"] == 218,
            "full-domain optional-withdrawal aggregate differs from the reported 218")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("bundle", "inputs", "output"):
        parser.add_argument("--" + flag, required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bound", type=lambda path: Path(path).resolve(),
                        help="Precompiled blocks/bound.cpp; otherwise compile in TMPDIR")
    args = parser.parse_args()
    try:
        require(args.workers > 0, "--workers must be positive")
        with TemporaryDirectory(prefix="reader-verifier-") as work:
            executable = args.bound or Path(work) / "bound"
            if args.bound is None:
                subprocess.run([os.environ.get("CXX", "g++"), "-O3", "-std=c++17",
                                str(args.bundle / "blocks" / "bound.cpp"), "-o", str(executable)],
                               check=True)
            records, counters = [], [0, 0, 0]
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                tasks = [(args.bundle, args.inputs, args.output, executable, name) for name in VIEWS]
                for name, rows, counts in pool.map(verify_view, tasks):
                    records.extend(rows)
                    counters = [a + b for a, b in zip(counters, counts)]
                    full = next(r for r in rows if r["space"] == "simplex" and r["update"] == "both")
                    print(f"{name}: {counts[0]} reconstructed witnesses, {counts[1]} separate-only "
                          f"edges, {counts[2]} excluded departure contexts; full/exit optimum "
                          f"{full['union_length']}", flush=True)
            require(len(records) == 48, "expected 48 reader graphs")
            totals = check_tables(args.bundle, args.output, records)
            print(f"48 graphs, 192 optimal lists, {counters[0]} reconstructed witnesses, "
                  f"{counters[1]} separate-only edges, {counters[2]} excluded departure contexts.")
            for (space, policy), row in totals.items():
                print(space, policy, *(row[field] for field in
                      ("reader_length", "union_length", "independent_length", "keep")))
    except (InvalidCertificate, KeyError, TypeError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")


if __name__ == "__main__":
    main()

