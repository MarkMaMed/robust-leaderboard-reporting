"""Exact and shared fractional entry graphs for the complete case-level census."""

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
    "space", "eligible", "selected_pair_tests", "single_loss_directions", "joint_tests",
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
            taxon[dataset,operation]=(operation, rows)
        else:
            incomplete += 1
    require(len({d for d,op in taxon})==expected, f"Unexpected dataset count in {path}")
    if family.startswith("genetic"):
        names.remove("CPA")
    names = sorted(names)
    for (dataset,key), (op, rows) in taxon.items():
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
        levels = [ranks[k][j] for k in (a, b, c, d)]
        possible = {(int(t < v) - int(t < u), int(t < y) - int(t < x))
                    for u, v, x, y in (levels,) for t in levels}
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



from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
def solve(row):
    board,ranks,solver,base=row
    args=SimpleNamespace(max_nodes=1000000)
    if str(base/'src') not in sys.path:sys.path.insert(0,str(base/'src'))
    from joint import clip
    ans=[]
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
            eligible=eligible, selected_pair_tests=eligible*(eligible-1)//2,
            single_loss_directions=risks, joint_tests=risks*(risks-1)//2,
            fractional_edges=len(fractional), integral_edges=len(integral),
            fractional_only_edges=len(extras), integral_patterns_tested=patterns,
            integral_list=len_i, integral_upper=upper_i, fractional_list=len_f,
            fractional_upper=upper_f, integral_nodes=nodes_i, fractional_nodes=nodes_f,
        )

        ans.append((dict(**board,space=space,**fields),chosen,relaxed))
    return ans

def main():
    parser=ArgumentParser()
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--solver',type=Path,required=True)
    parser.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    tasks=[]
    for family,expected in VIEWS:
        for count in (100,5000):
            for board,names,cols,raw,ranks,scores in slices(args.inputs/f'{family}_performance_top{count}.csv',family,count,expected):
                tasks.append((board,ranks,args.solver.resolve(strict=True),args.bundle.resolve()))
    assert len(tasks)==8670
    counts=defaultdict(Counter)
    ids=[]
    started=monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool,(out/'views.csv').open('w',newline='') as f:
        writer=DictWriter(f,fieldnames=(*BOARD_FIELDS,*FIELDS))
        writer.writeheader()
        for i,ans in enumerate(pool.map(solve,tasks,chunksize=3),1):
            for row,I,F in ans:
                writer.writerow(row)
                ids.append((I,F))
                for scope in (row['tag'],'all'):
                    val=counts[scope,row['space']]
                    val.update({k:row[k] for k in FIELDS if k!='space'})
                    val['cases']+=1
                    val['extra']+=row['fractional_only_edges']>0
                    val['shorter']+=row['integral_list']>row['fractional_upper']
                    val['unresolved']+=row['integral_list']<row['integral_upper'] or row['fractional_list']<row['fractional_upper']
            if i%100==0 or i==len(tasks):
                f.flush()
                print(i,row['tag'],round(monotonic()-started,1),flush=True)
    write_table(out/'totals.csv',('tag',*FIELDS,'cases','extra','shorter','unresolved'),
        [dict(tag=t,space=s,**counts[t,s]) for t,s in sorted(counts)])
    with (out/'indices.json.gz').open('wb') as raw:
        with GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as f:
            f.write(dumps(ids,separators=(',',':')).encode())
    for s in SPACES:print(s,counts['all',s])
if __name__=='__main__':main()
