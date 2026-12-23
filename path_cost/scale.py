"""Replay signed-gap state counts using archived public scPerturBench rank tables."""
import argparse
from bisect import bisect_left
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from math import comb
from pathlib import Path
import subprocess

CRITERIA_100 = (
    "Rank_pcc", "Rank_edistance", "Rank_mse", "Rank_deg", "Rank_was", "Rank_sym",
)
CRITERIA_5000 = ("Rank_pcc", "Rank_edistance", "Rank_mse", "Rank_sym")

# One fixed one-exception witness from the companion block experiment for each view.
# Values are cases, datasets, methods, two directions, exception dataset, default,
# alternate, integer weights, exact original gaps, exact post-entry gaps, input hash.
VIEWS = {
    "cellular_iid_100": (
        217, 12, 14, (("SCREEN", "baseMLP"), ("scPreGAN", "baseReg")),
        "KaggleCrossPatient", "baseMLP", "baseReg", (1, 0, 0, 0, 32, 0),
        ("212/651", "604/2387"), ("-233/2387", "-8/7161"),
        "189f6667dcbddacf636669a3e40d4994494deeaa7c5211d3133626f156e543fc",
    ),
    "cellular_iid_5000": (
        217, 12, 14, (("CellOT", "trainMean"), ("scGen", "baseControl")),
        "KaggleCrossPatient", "baseControl", "trainMean", (929, 2839, 0, 0),
        ("1/4", "95393/204414"), ("-1154/102207", "-495/272552"),
        "fc052100bd60e75bcc6a5f4d9b10d575c291d51955b88b19aa78a4c922bc4a4f",
    ),
    "chemical_single_100": (
        1008, 3, 9, (("biolord", "cycleCDR"), ("chemCPA", "baseReg")),
        "sciplex3_K562", "cycleCDR", "baseReg", (0, 11, 16, 0, 0, 0),
        ("2053/6804", "1741/6804"), ("-247/13608", "-113/27216"),
        "d912ab80f053a619b3e6d3447744de89fdbcfbddbdb0b9fda26cc31b6f6d8d86",
    ),
    "genetic_combo_100": (
        654, 4, 14, (("baseMLP", "baseControl"), ("biolord", "GeneCompass")),
        "Norman", "baseControl", "GeneCompass", (0, 0, 0, 0, 2, 9),
        ("689/2398", "905/3597"), ("-115/7194", "-16/1199"),
        "36db8b048e3a2811968cae4e8175c2e1a768225bb6767e0a1d1f543e21210e57",
    ),
    "genetic_single_100": (
        2181, 9, 14, (("GenePert", "GEARS"), ("trainMean", "scouter")),
        "Replogle_K562essential", "GEARS", "scouter", (0, 12, 0, 0, 11, 0),
        ("4639/16721", "12649/50163"), ("-1193/50163", "-106/16721"),
        "6f945be13393e03e61446957ef159dee0d02981a85ff118f4ff467b898742cb5",
    ),
    "genetic_single_5000": (
        2181, 9, 14, (("GenePert", "scouter"), ("linearModel", "biolord")),
        "Replogle_K562essential", "biolord", "scouter", (41, 0, 0, 6),
        ("9031/34169", "25747/102507"), ("-63/34169", "-604/102507"),
        "d35ee687ed8e06fa6916e7e3516dbc988b4fabc96d0f5c206dd168992e3ae224",
    ),
}
CPP_COLUMNS = (
    "complete", "dag_vertices", "dag_arcs", "completed_layers", "state_records",
    "transition_attempts", "peak_node_records", "peak_completed_layer_records",
    "last_layer_records", "sink_records", "propagation_ms", "enumeration_ms",
)


def read_labels(inputs, view):
    n, d, m, directions, exception, default, alternate, weights, old, post, digest = VIEWS[view]
    criteria = CRITERIA_5000 if view.endswith("_5000") else CRITERIA_100
    family, _, threshold = view.rpartition("_")
    path = inputs / f"{family}_performance_top{threshold}.csv"
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Archived input digest differs for {path.name}")
    cases = {}
    roster = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            name = row["method"]
            roster.add(name)
            key = row["DataSet"], row["op"]
            case = cases.setdefault(key, {})
            if name in case:
                raise ValueError(f"Duplicate method {name} in {key}")
            case[name] = tuple(int(row[j]) for j in criteria)
    methods = sorted(roster - ({"CPA"} if view.startswith("genetic_") else set()))
    datasets = sorted({key[0] for key, case in cases.items() if set(case) == roster})
    blocks = {dataset: [[0] * (2 * len(criteria)) for _ in methods] for dataset in datasets}
    originals = [0] * (2 * len(criteria))
    observed_cases = 0
    for (dataset, _), case in cases.items():
        if set(case) != roster:
            continue
        observed_cases += 1
        for j, column in enumerate(zip(*(case[method] for method in methods))):
            order = sorted(column)
            endpoints = [(case[a][j], case[b][j]) for a, b in directions]
            gaps = [bisect_left(order, b) - bisect_left(order, a) for a, b in endpoints]
            for direction, gap in enumerate(gaps):
                originals[2 * j + direction] += gap
            for template, rank in enumerate(column):
                reranked = sorted((*column, rank))
                for direction, (a, b) in enumerate(endpoints):
                    effect = int(rank < b) - int(rank < a)
                    exact = bisect_left(reranked, b) - bisect_left(reranked, a) - gaps[direction]
                    if effect != exact:
                        raise ValueError("Signed effect differs from direct competition reranking")
                    blocks[dataset][template][2 * j + direction] += effect
    if (observed_cases, len(datasets), len(methods)) != (n, d, m):
        raise ValueError(f"Unexpected cleaned dimensions in {view}")
    profile = [0] * len(originals)
    for dataset, templates in blocks.items():
        selected = methods.index(alternate if dataset == exception else default)
        for i, value in enumerate(templates[selected]):
            profile[i] += value

    def weighted(sums):
        return tuple(
            Fraction(sum(weights[j] * sums[2 * j + i] for j in range(len(criteria))),
                     n * sum(weights))
            for i in (0, 1)
        )

    actual_old = weighted(originals)
    actual_post = weighted([a + b for a, b in zip(originals, profile)])
    if actual_old != tuple(map(Fraction, old)) or actual_post != tuple(map(Fraction, post)):
        raise ValueError(f"Archived witness differs for {view}")
    return criteria, blocks


def path_count(d, m, budget):
    if budget < 0:
        return m ** d
    return m * sum(comb(d, k) * (m - 1) ** k for k in range(min(budget, d) + 1))


def benchmark(binary, view, criteria, blocks, mode, support, budget, args):
    n, d, m, *_ = VIEWS[view]
    paths = path_count(d, m, budget)
    explicit = paths if budget >= 0 and paths <= args.enum_limit else 0
    mask = sum(1 << j for j in support)
    config = (
        d, m, len(criteria), budget, mask, int(mode != "simplex"),
        args.repeats, args.record_limit, args.transition_limit, explicit,
    )
    lines = [" ".join(map(str, config))]
    lines += [" ".join(map(str, label)) for block in blocks.values() for label in block]
    result = subprocess.run([str(binary)], input="\n".join(lines) + "\n", check=True,
                            capture_output=True, text=True)
    summary, layers = result.stdout.splitlines()
    statistics = dict(zip(CPP_COLUMNS, summary.split(), strict=True))
    complete = int(statistics["complete"])
    statistics["complete"] = bool(complete)
    if not complete:
        statistics["sink_records"] = ""
    if statistics["enumeration_ms"] == "-1":
        statistics["enumeration_ms"] = ""
    row = dict(
        view=view, cases=n, datasets=d, methods=m, criteria=len(criteria),
        exception_budget=budget if budget >= 0 else "unrestricted", mode=mode,
        support="|".join(criteria[j] for j in support),
        support_size=len(support), labeled_paths=paths,
        exact_sink_set_verified=bool(complete and explicit), **statistics,
    )
    return row, layers.split()


def all_supports_row(view, rows):
    if not all(row["complete"] and row["exact_sink_set_verified"] for row in rows):
        raise ValueError("Default one-exception budget must finish for all measured supports")

    def aggregate(operation, field, cast=int):
        return operation(cast(row[field]) for row in rows)

    first = rows[0]
    return dict(
        view=view, cases=first["cases"], datasets=first["datasets"], methods=first["methods"],
        criteria=first["criteria"], supports=len(rows), labeled_paths=first["labeled_paths"],
        dag_vertices=int(first["dag_vertices"]), dag_arcs=int(first["dag_arcs"]),
        min_sink_records=aggregate(min, "sink_records"),
        max_sink_records=aggregate(max, "sink_records"),
        total_sink_records=aggregate(sum, "sink_records"),
        max_peak_node_records=aggregate(max, "peak_node_records"),
        max_peak_layer_records=aggregate(max, "peak_completed_layer_records"),
        total_state_records=aggregate(sum, "state_records"),
        total_transition_attempts=aggregate(sum, "transition_attempts"),
        sum_median_propagation_ms=round(aggregate(sum, "propagation_ms", float), 6),
        sum_median_enumeration_ms=round(aggregate(sum, "enumeration_ms", float), 6),
    )


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Directory with the archived rank CSV files")
    parser.add_argument("output", type=Path, help="Write all build and result files here")
    parser.add_argument("--cxx", default="g++", help="C++17 compiler executable")
    parser.add_argument("--repeats", type=int, choices=(1, 3, 5, 7), default=3)
    parser.add_argument("--record-limit", type=int, default=1_000_000)
    parser.add_argument("--transition-limit", type=int, default=10_000_000)
    parser.add_argument("--enum-limit", type=int, default=250_000)
    parser.add_argument("--deep", action="store_true", help="Also complete two large three-exception runs")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    binary = args.output.resolve() / "state_benchmark"
    subprocess.run([args.cxx, "-std=c++17", "-O3", "-Wall", "-Wextra", "-o", str(binary),
                    str(Path(__file__).with_name("scale.cpp"))], check=True)

    support_rows, comparison_rows, layer_rows, summaries = [], [], [], []
    for view in VIEWS:
        criteria, blocks = read_labels(args.inputs, view)
        measured = {}
        for size in range(1, 5):
            for support in combinations(range(len(criteria)), size):
                row, widths = benchmark(binary, view, criteria, blocks, "paper", support, 1, args)
                measured[support] = row, widths
                support_rows.append(row)
        summaries.append(all_supports_row(view, [row for row, _ in measured.values()]))
        for budget in (0, 1, 2, 3, -1):
            for mode in ("paper", "simplex", "uniform"):
                support = () if mode == "uniform" else tuple(range(4))
                if mode == "paper" and budget == 1:
                    row, widths = measured[support]
                else:
                    row, widths = benchmark(binary, view, criteria, blocks, mode, support,
                                            budget, args)
                comparison_rows.append(row)
                layer_rows.extend(
                    dict(view=view, exception_budget=row["exception_budget"], mode=mode,
                         layer=layer, records=int(width))
                    for layer, width in enumerate(widths)
                )
        print(f"{view}: archived witness and direct reranking verified; "
              f"{len(measured)} exact one-exception sink sets verified", flush=True)

    write_csv(args.output / "one_exception_summary.csv", summaries)
    write_csv(args.output / "one_exception_supports.csv", support_rows)
    write_csv(args.output / "growth.csv", comparison_rows)
    write_csv(args.output / "layers.csv", layer_rows)
    if args.deep:
        deep_args = argparse.Namespace(**(vars(args) | {
            "record_limit": 25_000_000, "transition_limit": 35_000_000,
            "enum_limit": 7_000_000,
        }))
        deep_rows = []
        for view in ("genetic_single_100", "cellular_iid_100"):
            criteria, blocks = read_labels(args.inputs, view)
            row, _ = benchmark(binary, view, criteria, blocks, "paper", tuple(range(4)), 3,
                               deep_args)
            if not row["complete"] or not row["exact_sink_set_verified"]:
                raise ValueError(f"Deep propagation or its direct enumeration did not finish for {view}")
            deep_rows.append(row)
            print(f"{view}: exact three-exception sink set verified", flush=True)
        write_csv(args.output / "deep_growth.csv", deep_rows)
    print("Finished state propagation and verification", flush=True)


if __name__ == "__main__":
    main()
