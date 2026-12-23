"""Exact pooled graphs for entrant templates with one dataset exception."""

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import gzip
from itertools import combinations, permutations
import json
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np

VIEWS = tuple(
    f"{family}_{size}"
    for family in ("cellular_iid", "cellular_ood", "chemical_combo", "chemical_single",
                   "genetic_combo", "genetic_single")
    for size in (100, 5000)
)


def archived_ranks(file, names, criteria, genetic):
    cases = {}
    full_roster = set()
    with file.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            name = row["method"]
            full_roster.add(name)
            case = cases.setdefault((row["DataSet"], row["op"]), {})
            if name in case:
                raise ValueError(f"{file}: duplicate result for {name}")
            case[name] = [int(row[key]) for key in criteria]
    if set(names) != full_roster - ({"CPA"} if genetic else set()):
        raise ValueError(f"{file}: changed roster")
    datasets = defaultdict(list)
    for (dataset, _), case in cases.items():
        if set(case) == full_roster:
            datasets[dataset].append([case[name] for name in names])
    return {key: np.asarray(datasets[key], dtype=np.int64).transpose(0, 2, 1)
            for key in sorted(datasets)}


def profile_totals(raw, direct=False):
    """Return original and within-block template rank sums, with ranks zero based."""
    old = []
    updated = []
    for rank in raw.values():
        if direct:
            # Rerank explicitly using sorted rows and first occurrence of a tie.
            def competed(row):
                unique, first = np.unique(np.sort(row), return_index=True)
                return first[np.searchsorted(unique, row)]

            original = np.apply_along_axis(competed, 2, rank).sum(axis=0)
            block = []
            for template in range(rank.shape[2]):
                expanded = np.concatenate((rank, rank[:, :, template:template + 1]), axis=2)
                reranked = np.apply_along_axis(competed, 2, expanded)
                block.append(reranked[:, :, :-1].sum(axis=0))
            updated.append(np.asarray(block).transpose(1, 2, 0))
        else:
            counts = (rank[..., None] > rank[:, :, None, :]).sum(axis=0)
            original = counts.sum(axis=2)
            updated.append(original[..., None] + counts)
        old.append(original)
    return np.asarray(old).sum(axis=0), np.asarray(updated)


def forms(raw, meta, archived_counts, direct):
    names = meta["names"]
    old, updated = profile_totals(raw, direct)
    n = sum(len(rows) for rows in raw.values())
    if not direct:
        if not np.array_equal(updated.sum(axis=0) - old[..., None], archived_counts):
            raise ValueError("Archived count tensor differs from raw order")
    if n != meta["summary"]["n"] or not np.array_equal(old, archived_counts.sum(axis=2)):
        raise ValueError("Archived case totals or original ranks differ from raw order")

    def leads(scores, vertices):
        a, b = vertices.T
        return (scores[..., b] - scores[..., a]).swapaxes(-1, -2)

    ordered = np.asarray(list(permutations(range(len(names)), 2)))
    eligible = (4 * leads(old, ordered) >= n).any(axis=1)
    vertices = ordered[eligible]
    original = leads(old, vertices)
    qualify = 4 * original - n
    whole = updated.sum(axis=0)
    constant_ids = [(i, i, -1) for i in range(len(names))]
    ids = constant_ids + [
        (base, alternate, block)
        for block in range(len(raw))
        for base, alternate in permutations(range(len(names)), 2)
    ]
    post = [
        leads(whole[:, :, base] + (updated[block, :, :, alt] - updated[block, :, :, base]
                                    if block >= 0 else 0), vertices)
        for base, alt, block in ids
    ]
    post = np.asarray(post)
    # For g <= 6, the old corner coordinates are bounded by 2*Q^2, their
    # post evaluation by 12*Q^2*P, and chord determinant products by its square.
    # In the primary construction, before reduction an old corner is at most
    # 2*g*Q^2. Require a more conservative bound for the runtime arithmetic.
    q_bound = max(1, int(np.abs(qualify).max()))
    p_bound = max(1, int(np.abs(post).max()))
    if (2 * 6**2 * q_bound**2 * p_bound)**2 >= 2**125:
        raise ValueError("Data outside the exact signed 128-bit arithmetic guard")
    return n, vertices.tolist(), original, qualify, post, ids


def load_gzip(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        return json.load(source)


def pair_keys(rows):
    return {tuple(row[:2]) for row in rows}


def references(bundle, tag, names, pairs, relax):
    fixed, free = [
        load_gzip(bundle / name / f"{tag}.simplex.json.gz")
        for name in ("templates", "entrant")
    ]
    for entry in (fixed, free):
        if entry["pairs"] != pairs or entry["names"] != names:
            raise ValueError("Archived comparison labels differ")
    fixed, separate = (fixed["results"]["addition"][name] for name in ("shared", "separate"))
    free = free["results"]["addition"]
    f, u, s = map(lambda item: pair_keys(item["witnesses"]), (fixed, free, separate))
    if not f <= u <= s or s != u | pair_keys(relax[f"{tag}.simplex"]["addition"]):
        raise ValueError("Archived graph inclusion failed")
    return [fixed, free, separate], [f, u, s]


def invoke(graph, work_file, qualify, post, edges, expected=None):
    with work_file.open("w", encoding="ascii") as out:
        out.write(f"{qualify.shape[1]} {len(qualify)} {len(edges)} {len(post)}\n")
        np.savetxt(out, qualify, fmt="%d")
        for a, b in edges:
            out.write(f"{a} {b} {int(expected is not None and (a,b) in expected)}\n")
        np.savetxt(out, post.reshape(-1, qualify.shape[1]), fmt="%d")
    with work_file.open(encoding="ascii") as source:
        args = [str(graph)] + (["--verify"] if expected is not None else [])
        response = subprocess.run(args, stdin=source, text=True, capture_output=True)
    work_file.unlink()
    print(response.stderr.strip(), flush=True)
    response.check_returncode()
    return [list(map(int, line.split())) for line in response.stdout.splitlines()]


def check_witnesses(found, qualify, post):
    for a, b, profile, *weights in found:
        if min(weights) < 0 or sum(weights) <= 0:
            raise ValueError("Invalid simplex witness")
        for v in (a, b):
            if sum(int(x) * w for x, w in zip(qualify[v], weights)) < 0:
                raise ValueError("Witness does not qualify an original comparison")
            if sum(int(x) * w for x, w in zip(post[profile, v], weights)) > 0:
                raise ValueError("Witness does not lose a comparison")


def solve(solver, pairs, edges):
    lines = [f"{len(pairs)} {len(edges)} 5000000"]
    lines += [f"{a} {b}" for a, b in sorted(edges)]
    answer = subprocess.run([str(solver)], input="\n".join(lines), text=True,
                            check=True, capture_output=True)
    stats, selected = answer.stdout.splitlines()
    size, upper, greedy, search_nodes = map(int, stats.split())
    chosen = list(map(int, selected.split()))
    check_list(pairs, edges, chosen)
    if size != len(chosen) or size != upper:
        raise ValueError("Exact maximum independent-set bound is open")
    return dict(chosen=chosen, upper=upper, greedy=greedy, search_nodes=search_nodes)


def check_list(pairs, edges, chosen):
    subset = set(chosen)
    if len(subset) != len(chosen) or not subset <= set(range(len(pairs))):
        raise ValueError("Invalid direction indices in selected list")
    if any(a in subset and b in subset for a, b in edges):
        raise ValueError("Selected list contains a conflict")


def simple_example_weights(original, post, directions, weights, n):
    used = [k for k, w in enumerate(weights) if w]
    if len(used) != 2:
        return weights
    i, j = used
    for total in range(2, min(64, sum(weights))):
        for a in range(1, total):
            b = total - a
            if all(
                4 * (int(original[v, i]) * a + int(original[v, j]) * b) >= n * total
                and int(post[v, i]) * a + int(post[v, j]) * b <= 0
                for v in directions
            ):
                simpler = [0] * len(weights)
                simpler[i], simpler[j] = a, b
                return simpler
    return weights


def describe_examples(rows, candidates, baseline, n, names, criteria, datasets,
                      original, post, ids, pairs, tag):
    available = set(baseline["chosen"])
    targets = sorted((line for line in rows if tuple(line[:2]) in candidates),
                     key=lambda x: (sum(weight != 0 for weight in x[3:]),
                                    not ({x[0], x[1]} <= available),
                                    sum(x[3:]), x[:3]))
    def average(array, v, weights):
        return str(Fraction(sum(int(x) * w for x, w in zip(array[v], weights)),
                            n * sum(weights)))
    results = []
    for a, b, profile, *weights in targets[:3]:
        base, alternate, block = ids[profile]
        if block < 0:
            raise ValueError("A constant template produced a new edge")
        weights = simple_example_weights(original, post[profile], (a, b), weights, n)
        results.append(dict(
            tag=tag, case_count=n, exception_dataset=datasets[block],
            default_template=names[base], exception_template=names[alternate],
            criteria=criteria, weights=weights,
            in_fixed_list=a in available and b in available,
            comparisons=[[names[method] for method in pairs[v]] for v in (a, b)],
            original=[average(original, v, weights) for v in (a, b)],
            post=[average(post[profile], v, weights) for v in (a, b)]
        ))
    return results


def save_csv(path, rows):
    assert rows
    with path.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tags", nargs="+", choices=VIEWS, default=VIEWS)
    parser.add_argument("--verify", action="store_true")
    config = parser.parse_args()
    config.output.mkdir(parents=True, exist_ok=True)
    relax = load_gzip(config.bundle / "entrant/relaxed_only_edges.json.gz")
    view_rows, examples = [], []
    for tag in config.tags:
        start = monotonic()
        print(tag, flush=True)
        with (config.bundle / "results" / f"{tag}.json").open(encoding="utf-8") as source:
            meta = json.load(source)
        with np.load(config.bundle / "results" / f"{tag}.npz") as source:
            archived_counts = source["C"]
        family, top = tag.rsplit("_", 1)
        inputs = config.inputs / f"{family}_performance_top{top}.csv"
        raw = archived_ranks(inputs, meta["names"], meta["criteria"], tag.startswith("genetic"))
        n, pairs, original, qualify, post, ids = forms(raw, meta, archived_counts, direct=False)
        references_, (constant, unrestricted, separate) = references(
            config.bundle, tag, meta["names"], pairs, relax)
        work = config.output / f"{tag}.graph_input.tmp"
        witnesses = invoke(config.graph.resolve(), work, qualify, post, sorted(unrestricted))
        check_witnesses(witnesses, qualify, post)
        edge_set = pair_keys(witnesses)
        if not constant <= edge_set <= unrestricted:
            raise ValueError("Dataset exception graph violated nesting")
        chosen = solve(config.solver.resolve(), pairs, edge_set)
        baseline_lengths = [len(graph["chosen"]) for graph in references_]
        for edge, baseline in zip((constant, unrestricted, separate), references_):
            check_list(pairs, edge, baseline["chosen"])
        fixed_len, unrestricted_len, separate_len = baseline_lengths
        exception_len = len(chosen["chosen"])
        if not fixed_len >= exception_len >= unrestricted_len >= separate_len:
            raise ValueError("Dataset exception one-loss length violated nesting")
        for example in describe_examples(witnesses, edge_set - constant, references_[0], n,
                                         meta["names"], meta["criteria"], list(raw),
                                         original, post, ids, pairs, tag):
            example["exception_count"] = len(raw[example["exception_dataset"]])
            examples.append(example)
        if config.verify:
            n2, pairs2, orig2, qualify2, post2, ids2 = forms(raw, meta, archived_counts, direct=True)
            if ((n, pairs, ids) != (n2, pairs2, ids2) or not np.array_equal(original, orig2)
                or not np.array_equal(qualify, qualify2) or not np.array_equal(post, post2)):
                raise ValueError("Direct reranking changes the feasible profile problem")
            check_witnesses(witnesses, qualify2, post2)
            every_pair = list(combinations(range(len(pairs)), 2))
            invoke(config.graph.resolve(), work, qualify2, post2[:len(meta["names"])],
                   every_pair, expected=constant)
            invoke(config.graph.resolve(), work, qualify2, post2, every_pair, expected=edge_set)
        with ((config.output / f"{tag}.json.gz").open("wb") as destination_file,
              gzip.GzipFile(filename="", fileobj=destination_file, mode="wb", mtime=0) as destination):
            payload = dict(tag=tag, n=n, datasets={key: len(value) for key, value in raw.items()},
                           names=meta["names"], criteria=meta["criteria"], pairs=pairs,
                           profiles=ids, witnesses=witnesses, result=chosen,
                           baseline_selected=[graph["chosen"] for graph in references_])
            destination.write(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        fixed_list = set(references_[0]["chosen"])
        exception_list = set(chosen["chosen"])
        view_rows.append(dict(
            view=tag, cases=n, datasets=len(raw), profiles=len(ids), eligible=len(pairs),
            fixed_edges=len(constant), exception_edges=len(edge_set),
            unrestricted_edges=len(unrestricted), separate_edges=len(separate),
            fixed_max=fixed_len, exception_max=exception_len, exception_upper=chosen["upper"],
            unrestricted_max=unrestricted_len, separate_max=separate_len,
            fixed_list_lost=len(fixed_list - exception_list),
            exception_list_added=len(exception_list - fixed_list),
            new_conflicts_on_fixed_list=sum(a in fixed_list and b in fixed_list
                                            for a, b in edge_set - constant),
            exception_common_unrestricted=len(exception_list & set(references_[1]["chosen"])),
            search_nodes=chosen["search_nodes"],
        ))
        print(view_rows[-1], f"elapsed={monotonic()-start:.2f}s", flush=True)
    save_csv(config.output / "views.csv", view_rows)
    totals = dict(view="totals", **{key: sum(row[key] for row in view_rows)
                                   for key in view_rows[0] if key != "view"})
    save_csv(config.output / "totals.csv", [totals])
    (config.output / "examples.json").write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

