"""Exact and shared fractional entry graphs for the frozen single-case sample."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from csv import DictReader, DictWriter
from fractions import Fraction
from gzip import GzipFile
from itertools import combinations, permutations, product
from json import dumps
from math import gcd
from pathlib import Path
from subprocess import run
import sys
from time import monotonic


VIEWS = (
    ("cellular_iid", 12), ("cellular_ood", 12), ("chemical_combo", 1),
    ("chemical_single", 3), ("genetic_combo", 4), ("genetic_single", 9),
)
SPACES = ("simplex", "near")
BOARD_FIELDS = (
    "tag", "dataset", "operation", "criteria", "incumbents", "incomplete_cases",
)
FIELDS = (
    "space", "eligible", "eligible_pairs", "single_loss_directions", "joint_tests",
    "fractional_edges", "integral_edges", "fractional_only_edges", "integral_patterns_tested",
    "integral_list", "integral_upper", "fractional_list", "fractional_upper",
    "integral_nodes", "fractional_nodes",
)


def require(test, message):
    if not test:
        raise ValueError(message)


def slices(path, family, count, expected):
    cases = defaultdict(dict)
    names = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        source = DictReader(stream)
        criteria = [column for column in source.fieldnames if column.startswith("Rank_")]
        scores = [source.fieldnames[source.fieldnames.index(column) - 1] for column in criteria]
        for row in source:
            key = row["DataSet"], row["op"]
            method = row["method"]
            require(method not in cases[key], f"Duplicate method in {path}, {key}")
            cases[key][method] = row
            names.add(method)
    taxon = {}
    incomplete = 0
    for dataset, operation in sorted(cases):
        rows = cases[dataset, operation]
        if rows.keys() == names:
            taxon.setdefault(dataset, (operation, rows))
        else:
            incomplete += 1
    require(len(taxon) == expected, f"Unexpected dataset count in {path}")
    if family.startswith("genetic"):
        names.remove("CPA")
    names = sorted(names)
    for dataset, (op, rows) in taxon.items():
        board = {
            "tag": f"{family}_{count}", "dataset": dataset, "operation": op,
            "criteria": len(criteria), "incumbents": len(names), "incomplete_cases": incomplete,
        }
        printed = [[int(rows[method][column]) for column in criteria] for method in names]
        rank = [
            [1 + sum(other[j] < row[j] for other in printed) for j in range(len(criteria))]
            for row in printed
        ]
        values = [[rows[method][column] for column in scores] for method in names]
        yield board, names, criteria, scores, rank, values


def transform(row, space):
    if space == "simplex":
        return tuple(row)
    return tuple(len(row) * coefficient + 3 * sum(row) for coefficient in row)


def axes(g):
    return [(tuple(int(i == j) for j in range(g)), ((1 << g) - 1) ^ (1 << i))
            for i in range(g)]


def cut_frontier(ranks, p, q, g):
    a, b = p
    c, d = q
    front = []
    for j in range(g):
        u, v, x, y = (ranks[k][j] for k in (a, b, c, d))
        possible = {(int(t < v) - int(t < u), int(t < y) - int(t < x))
                    for t in (u, v, x, y)}
        points = sorted(point for point in possible if not any(
            other != point and other[0] <= point[0] and other[1] <= point[1]
            for other in possible
        ))
        require(len(points) == 1 or
                points == [points[0], (points[0][0] + 1, points[0][1] - 1)],
                "Invalid single-case cut frontier")
        front.append(points)
    return front


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def fractional_witness(u, old_a, old_b, front, space):
    w = transform(u, space)
    divisor = gcd(*w)
    w = tuple(x // divisor for x in w)
    x = tuple(old + points[0][0] for old, points in zip(old_a, front))
    y = tuple(old + points[0][1] for old, points in zip(old_b, front))
    remaining = max(0, dot(w, y))
    split = []
    for mass, choices in zip(w, front):
        if len(choices) == 1 or mass == 0:
            split.append(Fraction(0))
            continue
        contribution = min(mass, remaining)
        remaining -= contribution
        split.append(Fraction(contribution, mass))
    require(remaining == 0, "Fractional mass did not fit the shared cut choices")
    lead = [Fraction(dot(w, old), sum(w)) for old in (old_a, old_b)]
    post = [Fraction(dot(w, tuple(z + k for z, k in zip(x, split))), sum(w)),
            Fraction(dot(w, tuple(z - k for z, k in zip(y, split))), sum(w))]
    require(min(lead) >= Fraction(1, 4) and max(post) <= 0, "Invalid fractional witness")
    return w, [str(k) for k in split], list(map(str, lead)), list(map(str, post))


def build_graphs(rank, space, clip):
    g = len(rank[0])
    base = axes(g)
    eligible = []
    old = []
    qualified = []
    best = []
    active = {}
    for a, b in permutations(range(len(rank)), 2):
        gaps = tuple(y - x for x, y in zip(rank[a], rank[b]))
        form = transform(tuple(4*z - 1 for z in gaps), space)
        if max(form) < 0:
            continue
        index = len(eligible)
        eligible.append((a, b))
        old.append(gaps)
        qualified.append(form)
        entry = transform(tuple(-d + int(d < 0) for d in gaps), space)
        best.append(entry)
        if max(entry) < 0:
            continue
        region = clip(clip(base, form, 1 << g), entry, 1 << (g + 1))
        if region:
            active[index] = region

    integral = set()
    fractional = set()
    extras = []
    patterns = 0
    for p, q in combinations(active, 2):
        region = clip(active[p], qualified[q], 1 << (g + 2))
        region = clip(region, best[q], 1 << (g + 3))
        if not region:
            continue
        frontier = cut_frontier(rank, eligible[p], eligible[q], g)
        cap = [len(points) - 1 for points in frontier]
        if not any(cap):
            integral.add((p, q))
            fractional.add((p, q))
            continue
        total = transform(tuple(
            -a - b - sum(points[0]) for a, b, points in zip(old[p], old[q], frontier)
        ), space)
        relaxed = clip(region, total, 1 << (g + 4))
        if not relaxed:
            continue
        fractional.add((p, q))

        # Restrict the common qualification and both independent loss inequalities
        # to a choice of one shared position per criterion.
        for assignment in product(*frontier):
            patterns += 1
            first = transform(tuple(-a - x for a, (x, _) in zip(old[p], assignment)), space)
            second = transform(tuple(-b - y for b, (_, y) in zip(old[q], assignment)), space)
            found = clip(clip(relaxed, first, 1 << (g + 5)), second, 1 << (g + 6))
            if found:
                integral.add((p, q))
                break
        else:
            w, mix, before, after = fractional_witness(
                relaxed[0][0], old[p], old[q], frontier, space
            )
            extras.append({
                "p": p, "q": q, "old_gaps": [old[p], old[q]],
                "minimal_cut_effects": frontier, "homogeneous_weights": w,
                "mass_on_second_cut": mix, "original_leads": before, "post_leads": after,
            })
    return eligible, integral, fractional, extras, len(active), patterns


def maximum(solver, n, edges, limit):
    lines = [f"{n} {len(edges)} {limit}"] + [f"{a} {b}" for a, b in sorted(edges)]
    result = run([str(solver)], check=True, input="\n".join(lines), capture_output=True, text=True)
    stats, chosen = result.stdout.splitlines()
    size, upper, _, nodes = map(int, stats.split())
    selected = list(map(int, chosen.split()))
    require(0 <= size <= upper <= n and len(set(selected)) == size, "Invalid graph bounds")
    require(all(0 <= i < n for i in selected), "Unrecognized list ID")
    picked = set(selected)
    require(not any(a in picked and b in picked for a, b in edges), "Conflict in selected list")
    return selected, size, upper, nodes


def write_table(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-nodes", type=int, default=1000000)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    solver = args.solver.resolve(strict=True)
    require(args.max_nodes >= 0, "Negative solver budget")
    sys.path.insert(0, str(args.bundle / "src"))
    from joint import clip

    boards = []
    rows = []
    records = []
    discrepancies = []
    totals = defaultdict(Counter)
    for family, expected in VIEWS:
        for count in (100, 5000):
            started = monotonic()
            for board, names, columns, score_fields, ranks, scores in slices(
                args.inputs / f"{family}_performance_top{count}.csv", family, count, expected
            ):
                boards.append(board)
                for space in SPACES:
                    directions, integral, fractional, extras, risks, patterns = build_graphs(
                        ranks, space, clip
                    )
                    chosen, len_i, upper_i, nodes_i = maximum(solver, len(directions), integral, args.max_nodes)
                    relaxed, len_f, upper_f, nodes_f = maximum(solver, len(directions), fractional, args.max_nodes)
                    require(integral <= fractional and len(extras) == len(fractional) - len(integral),
                            "Integral and fractional graphs are inconsistent")
                    require(len_f <= upper_i, "Relaxed list lower bound exceeds integral upper bound")
                    eligible = len(directions)
                    fields = dict(
                        eligible=eligible, eligible_pairs=eligible*(eligible-1)//2,
                        single_loss_directions=risks, joint_tests=risks*(risks-1)//2,
                        fractional_edges=len(fractional), integral_edges=len(integral),
                        fractional_only_edges=len(extras), integral_patterns_tested=patterns,
                        integral_list=len_i, integral_upper=upper_i, fractional_list=len_f,
                        fractional_upper=upper_f, integral_nodes=nodes_i, fractional_nodes=nodes_f,
                    )
                    rows.append(dict(**board, space=space, **fields))
                    totals[space].update(fields)
                    totals[space]["cases"] += 1
                    totals[space]["cases_with_extra_edges"] += bool(extras)
                    totals[space]["cases_with_shorter_relaxed_list"] += upper_f < len_i
                    totals[space]["cases_without_exact_list_lengths"] += (len_i < upper_i or len_f < upper_f)
                    records.append(dict(**board, space=space, names=names, directions=directions,
                                        integral_list=chosen, fractional_list=relaxed))
                    for extra in extras:
                        endpoints = [*directions[extra["p"]], *directions[extra["q"]]]
                        discrepancies.append(dict(**board, space=space, metrics=columns,
                            raw_score_columns=score_fields,
                            endpoints=[names[k] for k in endpoints],
                            ranks=[ranks[k] for k in endpoints],
                            published_scores=[scores[k] for k in endpoints], **extra))
            print(family, count, f"{monotonic()-started:.2f} sec", flush=True)
    require(len(boards) == 82 and len(rows) == 164, "Frozen 82-case sample is incomplete")
    write_table(args.output / "cases.csv", BOARD_FIELDS, boards)
    write_table(args.output / "views.csv", (*BOARD_FIELDS, *FIELDS), rows)
    write_table(args.output / "totals.csv",
                (*FIELDS, "cases", "cases_with_extra_edges", "cases_with_shorter_relaxed_list",
                 "cases_without_exact_list_lengths"),
                [dict(space=space, **totals[space]) for space in SPACES])
    with (args.output / "lists.json.gz").open("wb") as raw:
        with GzipFile(filename="", fileobj=raw, mtime=0, mode="wb") as compressed:
            compressed.write(dumps(records, separators=(",", ":")).encode("utf-8"))
    with (args.output / "fractional_only.json.gz").open("wb") as raw:
        with GzipFile(filename="", fileobj=raw, mtime=0, mode="wb") as compressed:
            compressed.write(dumps(discrepancies, separators=(",", ":")).encode("utf-8"))


if __name__ == "__main__":
    main()
