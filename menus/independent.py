"""Verify template-menu counts, selections and optimality from the pinned raw rankings."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE))
from live.verify import IntegerProof


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def raw_counts(path, pin, names, criteria, number, excluded):
    if sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError(f"Unexpected input digest for {path.name}")
    cases = defaultdict(dict)
    roster = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            case = cases[row["DataSet"], row["op"]]
            model = row["method"]
            assert model not in case
            roster.add(model)
            case[model] = [int(row[field]) for field in criteria]
    assert roster - excluded == set(names)
    grouped = defaultdict(list)
    for (dataset, _), case in cases.items():
        if case.keys() == roster:
            grouped[dataset].append([case[model] for model in names])
    assert sum(map(len, grouped.values())) == number
    blocks = []
    for name in sorted(grouped):
        rows = np.asarray(grouped[name], dtype=np.int64).transpose(0, 2, 1)
        blocks.append(np.count_nonzero(rows[..., :, None] > rows[..., None, :], axis=0))
    return np.asarray(blocks)


def margins(total, number):
    ranks = total.sum(axis=2)
    pairs = np.array(list(permutations(range(ranks.shape[1]), 2)))

    def lead(scores):
        return (scores[..., pairs[:, 1]] - scores[..., pairs[:, 0]]).swapaxes(-1, -2)

    qualify = 4 * lead(ranks) - number
    eligible = (qualify >= 0).any(axis=1)
    pairs = pairs[eligible]
    return pairs, qualify[eligible], lead


def scenarios(counts, pairs, lead):
    total = counts.sum(axis=0)
    ranks = total.sum(axis=2)
    clones = lead(total.transpose(2, 0, 1))
    changes = lead(counts.transpose(0, 3, 1, 2))
    models = range(ranks.shape[1])
    fixed, extra = [], []
    for drop in (-1, *models):
        present = (pairs != drop).all(axis=1)
        before = lead(ranks if drop < 0 else ranks - total[:, :, drop])
        surviving = [i for i in models if i != drop]
        base = before + clones
        unchanged_and_fixed = np.vstack((before[None, ...], base[surviving]))
        changed = np.stack([
            base[first] - changes[block, first] + changes[block, other]
            for block in range(len(counts))
            for first, other in permutations(surviving, 2)
        ])
        for values in (unchanged_and_fixed, changed):
            values[:, ~present, :] = 1
        fixed.append((unchanged_and_fixed, present))
        extra.append((changed, present))
    return fixed, extra


def simplex_losses(qualify, post):
    # Vertices of a simplex clipped by one halfspace are axes and edge crossings.
    limit = int(np.abs(qualify).max()) * int(np.abs(post).max())
    if limit >= 2**62:
        raise ValueError("Loss calculation exceeds signed arithmetic guard")
    result = np.empty(post.shape[:2], dtype=bool)
    for index, old in enumerate(qualify):
        new = post[:, index]
        valid = (new[:, old >= 0] <= 0).any(axis=1)
        for positive in np.flatnonzero(old > 0):
            for negative in np.flatnonzero(old < 0):
                valid |= new[:, negative] * old[positive] - new[:, positive] * old[negative] <= 0
        result[:, index] = valid
    return result


def edges(losses):
    return set(zip(*np.nonzero(np.triu(losses.T @ losses, k=1))))


def continuous_graph(program, file, qualify, post, candidates, crosscheck):
    if not candidates:
        return set()
    candidates = sorted(candidates)
    # Signed 128-bit intermediates include products of two lead evaluations,
    # each on weights formed by intersecting two old qualification planes.
    metrics = qualify.shape[1]
    q_max = max(1, int(np.abs(qualify).max()))
    post_max = max(1, int(np.abs(post).max()))
    if (2 * metrics**2 * q_max**2 * post_max)**2 >= 2**125:
        raise ValueError("Continuous graph exceeds signed arithmetic guard")

    def run(expected=None):
        with file.open("w", encoding="ascii") as out:
            out.write(f"{qualify.shape[1]} {len(qualify)} {len(candidates)} {len(post)}\n")
            np.savetxt(out, qualify, fmt="%d")
            for first, second in candidates:
                marked = expected is not None and (first, second) in expected
                out.write(f"{first} {second} {int(marked)}\n")
            np.savetxt(out, post.reshape(-1, qualify.shape[1]), fmt="%d")
        args = [program] + (["--verify"] if expected is not None else [])
        with file.open(encoding="ascii") as source:
            return subprocess.run(args, stdin=source, capture_output=True, check=True, text=True)

    found = set()
    for line in run().stdout.splitlines():
        first, second, profile, *weight = map(int, line.split())
        assert (first, second) not in found
        assert len(weight) == qualify.shape[1] and min(weight) >= 0 and sum(weight) > 0
        for index in (first, second):
            assert sum(a * int(b) for a, b in zip(weight, qualify[index])) >= 0
            assert sum(a * int(b) for a, b in zip(weight, post[profile, index])) <= 0
        found.add((first, second))
    assert found <= set(candidates)
    if crosscheck:
        run(found)
    return found


def coverage_masks(groups, equal):
    actual = set()
    for post, present in groups:
        valid = equal[None, :] & present[None, :] & (post.sum(axis=2) > 0)
        packed = np.packbits(valid, axis=1, bitorder="little")
        actual.update(int.from_bytes(row.tobytes(), "little") for row in packed)
    minimal = []
    for mask in sorted(actual, key=lambda mask: (mask.bit_count(), mask)):
        if all(mask & smaller != smaller for smaller in minimal):
            minimal.append(mask)
    return minimal


def verify_policy(table, certificates, indices, equal, graphs, masks):
    index_map = {i: at for at, i in enumerate(indices)}
    local_mask = (1 << len(indices)) - 1
    assert all(mask & ~local_mask == 0 for mask in masks)
    assert table["eligible"] == len(indices) and table["equal"] == int(equal.sum())
    for mode, original_edges in graphs.items():
        conflicts = {(index_map[a], index_map[b]) for a, b in original_edges}
        prefix = mode + "_"
        assert table[prefix + "edges"] == len(conflicts)
        assert certificates[mode]["ids"] == indices
        proof = IntegerProof(len(indices), conflicts)
        length = table[prefix + "length"]
        proof.rule_out([(local_mask, length + 1)])
        lists = certificates[mode]["lists"]
        assert set(lists) == {"longest", "coverage", "conditional"}
        for objective, selected in lists.items():
            assert len(set(selected)) == len(selected)
            assert all(0 <= i < len(indices) for i in selected)
            selected = set(selected)
            assert all(a not in selected or b not in selected for a, b in conflicts)
            if objective in ("longest", "conditional"):
                assert len(selected) == length
            if objective == "longest":
                continue
            if objective == "coverage":
                assert all(equal[i] for i in selected)
            bits = sum(1 << index for index in selected)
            score = table[prefix + objective]
            assert min((bits & mask).bit_count() for mask in masks) == score
            quotas = [(mask, score + 1) for mask in masks]
            if objective == "conditional":
                quotas.append((local_mask, length))
            proof.rule_out(quotas)
        proof.partition.cache_clear()


def verify_job(tag, omit, counts, names, number, views, restores, cert_file, program, file, all_exact):
    total = counts.sum(axis=0)
    pairs, qualify, lead = margins(total, number)
    fixed, extra = scenarios(counts, pairs, lead)
    fixed_post = np.concatenate([post for post, _ in fixed])
    equal = qualify.sum(axis=1) >= 0
    g = qualify.shape[1]
    ones = np.ones((1, g), dtype=np.int64)
    axes = np.eye(g, dtype=np.int64)
    panels = {
        "equal": ones,
        "minus": np.vstack((ones, 1 - axes)),
        "tilt": np.vstack((ones, 3 + g * axes)),
        "axes": np.vstack((ones, axes)),
    }
    cert = {(d["template"], d["panel"], d["mode"]): d for d in load_json(cert_file)}
    assert len(cert) == 12

    def verify(template, panel, use, per, across, groups):
        assert per <= across
        indices = np.flatnonzero(use).tolist()
        local_groups = [(post[:, use, :], present[use]) for post, present in groups]
        masks = coverage_masks(local_groups, equal[use])
        table = views.pop((tag, omit, template, panel))
        docs = {mode: cert.pop((template, panel, mode)) for mode in ("per", "across")}
        verify_policy(table, docs, indices, equal[use], {"per": per, "across": across}, masks)

    for panel, weights in panels.items():
        allowed = qualify @ weights.T >= 0
        loss = (fixed_post @ weights.T <= 0) & allowed[None, ...]
        across = edges(loss.any(axis=2))
        per = set().union(*(edges(loss[:, :, i]) for i in range(len(weights))))
        verify("fixed", panel, allowed.any(axis=1), per, across, fixed)
    across = edges(simplex_losses(qualify, fixed_post))
    per = continuous_graph(program, file, qualify, fixed_post, across, True)
    all_directions = np.ones(len(qualify), dtype=bool)
    verify("fixed", "simplex", all_directions, per, across, fixed)
    for post, _ in extra:
        candidates = edges(simplex_losses(qualify, post))
        per |= continuous_graph(program, file, qualify, post, candidates - per, all_exact or bool(omit))
        across |= candidates
    verify("exception", "simplex", all_directions, per, across, fixed + extra)
    assert not cert

    if tag.startswith("cellular"):
        rank_sums = total.sum(axis=2)
        for index, held in enumerate(names):
            keep = [i for i in range(len(names)) if i != index]
            reduced = total[:, keep, :][:, :, keep]
            _, q, restored_lead = margins(reduced, number)
            actual = restored_lead(rank_sums[:, keep])[None, ...]
            across = edges(simplex_losses(q, actual))
            common = continuous_graph(program, file, q, actual, across, True)
            allowed = q.sum(axis=1) >= 0
            equal_post = actual.sum(axis=2)
            equal_edges = edges(allowed & (equal_post <= 0))
            strict = edges(allowed & (equal_post < 0))
            expected = restores.pop((tag, omit, held))
            assert expected == dict(equal=len(equal_edges), strict=len(strict), common=len(common), across=len(across)), (
                tag, omit, held, expected, len(equal_edges), len(strict), len(common), len(across)
            )
    print(f"{tag}, baseline pair excluded={bool(omit)}: verified six panels and twelve policies", flush=True)


def read_table(path, labels):
    result = {}
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            key = tuple(int(row.pop(label)) if label == "omit" else row.pop(label) for label in labels)
            assert key not in result
            result[key] = {name: int(value) for name, value in row.items()}
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ("inputs", "tables", "certificates", "workdir"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--verify-all-exceptions", action="store_true")
    parser.add_argument("--only-omitted", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python assertions")
    args.workdir.mkdir(parents=True, exist_ok=True)
    views = read_table(args.tables / "views.csv", ("view", "omit", "template", "panel"))
    restores = read_table(args.tables / "restore.csv", ("view", "omit", "held"))
    assert len(views) == 96 and len(restores) == 104, (len(views), len(restores))
    if args.only_omitted:
        views = {key: row for key, row in views.items() if key[1] == 1}
        restores = {key: row for key, row in restores.items() if key[1] == 1}
    manifest = load_json(BUNDLE / "reader_coverage/sources.json")
    tags = sorted({key[0] for key in views})
    jobs = sorted({key[:2] for key in views})
    with TemporaryDirectory(dir=args.workdir.resolve()) as scratch:
        scratch = Path(scratch)
        program = scratch / "graph"
        subprocess.run(["g++", "-O3", "-std=c++17", BUNDLE / "blocks/graph.cpp", "-o", program], check=True)
        for tag in tags:
            metadata = load_json(BUNDLE / "results" / f"{tag}.json")
            stem, top = tag.rsplit("_", 1)
            name = f"{stem}_performance_top{top}.csv"
            pin = manifest["inputs/" + name]["sha256"]
            names = metadata["names"]
            number = metadata["summary"]["n"]
            counts = raw_counts(
                args.inputs / name, pin, names, metadata["criteria"], number,
                {"CPA"} if tag.startswith("genetic") else set(),
            )
            with np.load(BUNDLE / "results" / f"{tag}.npz") as archived:
                assert np.array_equal(counts.sum(axis=0), archived["C"])
            for job, omit in jobs:
                if job != tag:
                    continue
                keep = [i for i, name in enumerate(names) if not omit or name not in {"baseReg", "baseMLP"}]
                assert len(keep) == len(names) - 2 * omit
                chosen = [names[i] for i in keep]
                final_counts = counts[:, :, keep, :][:, :, :, keep]
                cert = args.certificates / f"{tag}{omit}.json"
                verify_job(tag, omit, final_counts, chosen, number, views, restores, cert,
                           program, scratch / "profiles.txt", args.verify_all_exceptions)
    assert not views and not restores
    print(f"Verified {len(jobs)} view/omission cases. Full exception graph cross-check requested: {args.verify_all_exceptions}.")


if __name__ == "__main__":
    main()

