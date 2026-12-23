"""Assemble the twelve independently verified views into CSV summaries."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictWriter
from pathlib import Path

from sweep import MARGINS, MODES, read_json


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = tuple(rows[0])
    with path.open("w", newline="") as stream:
        writer = DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report(directory):
    paths = sorted(directory.glob("*.verified.json.gz"))
    assert len(paths) == 12, f"Expected twelve independent verification records, found {len(paths)}"
    totals = {str(margin): Counter() for margin in MARGINS}
    views, lists, differences, hashes, verification = [], [], [], [], []
    for path in paths:
        verified = read_json(path)
        tag = verified["tag"]
        view = read_json(directory / f"{tag}.json.gz")
        assert len(view["layers"]) == len(verified["checks"]) == len(MARGINS)
        names, pairs = view["names"], view["pairs"]
        hashes.append({field: verified[field] for field in ("tag", "input", "sha256", "incomplete_cases")})
        witnesses = {mode: {(p, q): rest for p, q, *rest in view["witnesses"][mode]} for mode in MODES}
        for level, (layer, checked) in enumerate(zip(view["layers"], verified["checks"])):
            margin = str(MARGINS[level])
            assert layer["margin"] == checked["margin"] == margin
            row = dict(
                tag=tag, margin=margin, cases=view["cases"], criteria=len(view["criteria"]),
                incumbents=len(names), eligible=len(layer["eligible"]), safe=len(layer["eligible"]) - len(layer["risky"]),
            )
            for mode in MODES:
                row[f"{mode}_optimum"] = len(layer[mode]["chosen"])
                row[f"{mode}_edges"] = layer[mode]["edges"]
                row[f"{mode}_upper_nodes"] = layer[mode]["upper_nodes"]
                verification.append(dict(
                    tag=tag, margin=margin, mode=mode, **{
                        key: checked[mode].get(key, 0) for key in (
                            "pairs", "contexts", "individual_exclusions", "integer_separation",
                            "rational_boundaries", "integer_search_exclusions", "upper_nodes",
                        )
                    }
                ))
                for i, p in enumerate(layer[mode]["chosen"], 1):
                    winner, loser = (names[k] for k in pairs[p])
                    lists.append(dict(tag=tag, margin=margin, mode=mode, position=i, ahead=winner, behind=loser))
            row["shared_gain"] = row["integer_optimum"] - row["independent_optimum"]
            row["fractional_extra_edges"] = row["fractional_edges"] - row["integer_edges"]
            row["independent_extra_edges"] = row["independent_edges"] - row["integer_edges"]
            assert row["shared_gain"] >= 0
            assert 0 <= row["fractional_extra_edges"] <= row["independent_extra_edges"]
            if row["fractional_extra_edges"]:
                for (p, q), (top, drop, weight, _) in sorted(witnesses["fractional"].items()):
                    if top < level or witnesses["integer"].get((p, q), (-1,))[0] >= level:
                        continue
                    a, b = (names[k] for k in pairs[p])
                    c, d = (names[k] for k in pairs[q])
                    differences.append(dict(
                        tag=tag, margin=margin, first_ahead=a, first_behind=b, second_ahead=c, second_behind=d,
                        withdrawn="" if drop == -1 else names[drop], weight=" ".join(map(str, weight)),
                    ))
            views.append(row)
            totals[margin].update({key: value for key, value in row.items() if key not in (
                "tag", "margin", "cases", "criteria", "incumbents"
            )})
            totals[margin].update(
                views=1,
                strict_advantage_views=int(row["shared_gain"] > 0),
                fractional_difference_views=int(row["fractional_extra_edges"] > 0),
            )
    pooled = [dict(margin=margin, **values) for margin, values in totals.items()]
    control = next(row for row in pooled if row["margin"] == "1/4")
    assert tuple(control[k] for k in (
        "eligible", "safe", "integer_optimum", "independent_optimum", "integer_edges", "independent_edges",
    )) == (1380, 193, 365, 333, 39410, 41088)
    assert len(views) == 72 and len(verification) == 216
    diagnostic_columns = ("tag", "margin", "first_ahead", "first_behind", "second_ahead", "second_behind",
                          "withdrawn", "weight")
    assert len(differences) == sum(row["fractional_extra_edges"] for row in pooled)
    write_csv(directory / "views.csv", views)
    write_csv(directory / "totals.csv", pooled)
    write_csv(directory / "selected_lists.csv", lists)
    write_csv(directory / "fractional_only_edges.csv", differences, diagnostic_columns)
    write_csv(directory / "verified_inputs.csv", hashes)
    write_csv(directory / "verification.csv", verification)
    for row in pooled:
        print(row)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    report(parser.parse_args().directory)

