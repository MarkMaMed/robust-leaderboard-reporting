"""Replay and independently verify near-equal template/exit results from a v18 bundle."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


def transform(forms):
    """Substitute w = 3/(4g) + x/4 and clear the positive denominator 4g."""
    return 3 * forms.sum(axis=-1, keepdims=True) + forms.shape[-1] * forms


def primitive(forms):
    # Dividing a complete linear form by a positive common factor keeps
    # its sign at every reader while reducing exact graph intermediates.
    divisor = np.maximum(1, np.gcd.reduce(np.abs(forms), axis=-1, keepdims=True))
    return forms // divisor


def init(bundle, inputs, output):
    global menu, verify, pins, raw_path, out
    sys.path.insert(0, str(bundle))
    os.chdir(bundle)
    from menus import replay, independent
    menu = replay
    verify = independent
    menu.I = raw_path = inputs
    menu.O = out = output
    pins = verify.load_json(bundle / "reader_coverage/sources.json")


def file_and_pin(tag):
    stem, top = tag.rsplit("_", 1)
    name = f"{stem}_performance_top{top}.csv"
    return raw_path / name, pins["inputs/" + name]["sha256"]


def checked_graph(profile_file, q, profiles, candidates):
    if not candidates:
        return set()
    q, profiles = primitive(q), primitive(profiles)
    g = q.shape[1]
    old_max = max(1, int(np.abs(q).max()))
    new_max = max(1, int(np.abs(profiles).max()))
    if (2 * g**2 * old_max**2 * new_max)**2 >= 2**125:
        raise ValueError(f"Near-equal input exceeds the exact signed arithmetic guard: {g}, {old_max}, {new_max}")
    rows = menu.blocks.invoke(out / "graph", profile_file, q, profiles, sorted(candidates))
    menu.blocks.check_witnesses(rows, q, profiles)
    graph = {tuple(row[:2]) for row in rows}
    if len(graph) != len(rows) or not graph <= candidates:
        raise ValueError("Repeated or unexpected same-reader edge")
    return graph


def archive_comparison(tag, directions, per, across):
    fixed = menu.blocks.load_gzip(menu.B / "templates" / f"{tag}.near.json.gz")
    shared = menu.blocks.pair_keys(fixed["results"]["both"]["shared"]["witnesses"])
    assert directions == fixed["pairs"] and per == shared, (tag, "fixed same-reader archive")
    free = menu.blocks.load_gzip(menu.B / "reader_coverage/reader-graphs" / f"{tag}.near.both.json.gz")
    assert directions == free["pairs"] and across <= menu.blocks.pair_keys(free["union"]), (
        tag, "fixed across-reader bound"
    )


def replay_job(tag):
    path, pin = file_and_pin(tag)
    if sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError(f"Unexpected raw input digest for {path.name}")
    raw, metadata = menu.extract(tag, 0)
    counts, directions, old, q, entrants, profiles = menu.compute(raw, metadata)
    q = transform(q)
    eligible = (q >= 0).any(axis=1)
    assert eligible.any()
    q = q[eligible]
    directions = [pair for pair, keep in zip(directions, eligible) if keep]
    old, entrants = old[eligible], entrants[:, eligible]
    a, b = np.asarray(directions).T
    losses_from_exit = (counts[:, b, :] - counts[:, a, :]).transpose(2, 1, 0)
    fixed, exceptions = [], []
    for drop in range(-1, len(metadata["names"])):
        stays = (profiles[:, 0] != drop) & (profiles[:, 1] != drop)

        def leads(scores):
            if drop >= 0:
                scores = scores - losses_from_exit[drop]
                scores[:, (a == drop) | (b == drop), :] = 1
            return transform(scores)

        fixed.append(leads(np.concatenate((old[None, ...], entrants[stays & (profiles[:, 2] < 0)]))))
        exceptions.append(leads(entrants[stays & (profiles[:, 2] >= 0)]))
    fixed = np.concatenate(fixed)
    rows, cert = [], []
    valid = np.ones(len(directions), dtype=bool)

    def report(template, per, across):
        prev = len(cert)
        row = menu.report(tag, 0, template, "near", directions, q, counts, per, across, valid, cert)
        rows.append(row)
        for document in cert[prev:]:
            edges = {"per": per, "across": across}[document["mode"]]
            document["edges"] = sorted(edges)

    # Graph inputs are private to this job. Neither workers with the same tag
    # nor an optional restoration pass would share an input pathname.
    with TemporaryDirectory(prefix=f"{tag}-", dir=out / "tmp") as scratch:
        graph_input = Path(scratch) / "profiles.txt"
        across = menu.graph(menu.loss_matrix(q, fixed))
        per = checked_graph(graph_input, q, fixed, across)
        archive_comparison(tag, directions, per, across)
        report("fixed", per, across)
        for post in exceptions:
            possible = menu.graph(menu.loss_matrix(q, post))
            per |= checked_graph(graph_input, q, post, possible - per)
            across |= possible
        report("exception", per, across)

    document = {"directions": directions, "policies": cert}
    (out / f"{tag}.json").write_text(json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{tag}: fixed and exception solved with exact integer upper bounds", flush=True)
    return rows


def verify_job(tag):
    path, pin = file_and_pin(tag)
    metadata = verify.load_json(menu.B / "results" / f"{tag}.json")
    names, n = metadata["names"], metadata["summary"]["n"]
    counts = verify.raw_counts(path, pin, names, metadata["criteria"], n,
                               {"CPA"} if tag.startswith("genetic") else set())
    pooled = counts.sum(axis=0)
    with np.load(menu.B / "results" / f"{tag}.npz") as reference:
        assert np.array_equal(pooled, reference["C"])
    candidates, base_q, lead = verify.margins(pooled, n)
    full_qualify = transform(base_q)
    selected = (full_qualify >= 0).any(axis=1)
    q = full_qualify[selected]
    directions = candidates[selected]
    fixed, exceptions = verify.scenarios(counts, candidates, lead)

    # Recompute the equal-weight objectives from each explicit active-profile
    # mask rather than using the generating solver's maximum-risk formula.
    equal = base_q[selected].sum(axis=1) >= 0
    assert np.array_equal(equal, q.sum(axis=1) >= 0)
    groups = [(post[:, selected, :], present[selected]) for post, present in fixed + exceptions]
    fixed_groups, exception_groups = groups[:len(fixed)], groups[len(fixed):]
    post = np.concatenate([scores for scores, _ in fixed_groups])
    views = verify.read_table(out / "views.csv", ("view", "omit", "template", "panel"))
    proof = verify.load_json(out / f"{tag}.json")
    assert proof["directions"] == directions.tolist()
    documents = {(d["template"], d["mode"]): d for d in proof["policies"]}
    assert len(documents) == len(proof["policies"]) == 4

    def check(template, per, across, groups):
        assert per <= across
        policies = {mode: documents.pop((template, mode)) for mode in ("per", "across")}
        assert policies["per"]["edges"] == [list(e) for e in sorted(per)]
        assert policies["across"]["edges"] == [list(e) for e in sorted(across)]
        masks = verify.coverage_masks(groups, equal)
        verify.verify_policy(views[tag, 0, template, "near"], policies,
                             list(range(len(q))), equal, {"per": per, "across": across}, masks)

    with TemporaryDirectory(prefix=f"verify-{tag}-", dir=out / "tmp") as scratch:
        profile_file = Path(scratch) / "profiles.txt"
        binary = out / "graph"
        near_post = transform(post)
        across = verify.edges(verify.simplex_losses(q, near_post))
        per = verify.continuous_graph(binary, profile_file, primitive(q), primitive(near_post), across, True)
        archive_comparison(tag, directions.tolist(), per, across)
        check("fixed", per, across, fixed_groups)
        for scores, _ in exception_groups:
            near_post = transform(scores)
            possible = verify.edges(verify.simplex_losses(q, near_post))
            per |= verify.continuous_graph(binary, profile_file, primitive(q), primitive(near_post), possible - per, True)
            across |= possible
        check("exception", per, across, groups)
    assert not documents
    print(f"{tag}: independently verified both graphs, selections, coverage, and upper bounds", flush=True)


def totals(rows):
    fields = ("eligible", "equal", "per_edges", "across_edges", "per_length", "across_length",
              "per_coverage", "across_coverage", "per_conditional", "across_conditional")
    return [
        dict(template=template, **{field: sum(row[field] for row in rows if row["template"] == template)
                                  for field in fields})
        for template in ("fixed", "exception")
    ]


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ("bundle", "inputs", "output"):
        parser.add_argument(f"--{arg}", required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not __debug__ or args.workers < 1:
        parser.error("Enable assertions and use at least one worker")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "tmp").mkdir(exist_ok=True)
    os.environ["TMPDIR"] = str(args.output / "tmp")
    os.environ["XDG_CACHE_HOME"] = str(args.output / "tmp")
    init(args.bundle, args.inputs, args.output)
    subprocess.run(["g++", "-O3", "-std=c++17", menu.B / "blocks/graph.cpp", "-o", out / "graph"],
                   check=True)
    if not args.verify:
        subprocess.run(["g++", "-O3", "-std=c++17", menu.B / "templates/independent.cpp",
                        "-o", out / "independent"], check=True)
    tags = menu.blocks.VIEWS
    job = verify_job if args.verify else replay_job
    if args.workers == 1:
        finished = list(map(job, tags))
    else:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as executor:
            finished = list(executor.map(job, tags))
    if args.verify:
        archived = verify.read_table(out / "views.csv", ("view", "omit", "template", "panel"))
        assert set(archived) == {(tag, 0, template, "near") for tag in tags for template in ("fixed", "exception")}
        rows = [dict(values, template=key[2]) for key, values in archived.items()]
        expected_totals = [{k: str(v) for k, v in row.items()} for row in totals(rows)]
        with (out / "totals.csv").open(encoding="utf-8", newline="") as stream:
            assert list(csv.DictReader(stream)) == expected_totals
        print(f"Verified {len(tags)} views, {len(rows)} panels, and {2 * len(rows)} policies.")
    else:
        rows = [row for group in finished for row in group]
        menu.write_rows(out / "views.csv", rows)
        menu.write_rows(out / "totals.csv", totals(rows))
        for row in totals(rows):
            print(row)


if __name__ == "__main__":
    main()

