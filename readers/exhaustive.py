"""Independent exhaustive checks for the readers and frozen-list audit."""
import ast
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def snippets(path, names):
    source = ast.parse(path.read_text())
    selected = {f.name: f for f in source.body if isinstance(f, ast.FunctionDef) and f.name in names}
    assert set(selected) == set(names)
    scope = dict(np=np, Counter=Counter, defaultdict=defaultdict, Fraction=Fraction, product=product)
    exec(compile(ast.Module(body=list(selected.values()), type_ignores=[]), str(path), "exec"), scope)
    return scope


def effects(row, p, q):
    choices = set()
    before = [[sum(rank < row[j] for rank in row) for j in pair] for pair in (p, q)]
    for position in range(-1, max(row) + 1):
        augmented = (*row, position)
        after = [[sum(rank < row[j] for rank in augmented) for j in pair] for pair in (p, q)]
        choices.add(tuple((s[1] - s[0]) - (r[1] - r[0]) for r, s in zip(before, after)))
    return choices


def capacity_checks():
    primary = snippets(ROOT / "readers/readers.py", {"capacity"})
    done = 0
    for m in range(2, 5):
        pairs = [(a, b) for a in range(m) for b in range(m) if a != b]
        raw = np.asarray(list(product(range(4), repeat=m))).reshape(-1, 1, m)
        for p, q in combinations(pairs, 2):
            enumerated = verified_formula = 0
            for row in raw[:, 0, :]:
                choices = effects(tuple(row), p, q)
                independent = tuple(min(v[j] for v in choices) for j in (0, 1))
                cap = int(independent not in choices)
                enumerated += cap
                a, b, c, d = (row[j] for j in p + q)
                disjoint = (b < a and d < c and max(b, d) >= min(a, c))
                containment_a = b < a and c <= b and a <= d
                containment_b = d < c and a <= d and c <= b
                assert cap == int(disjoint or containment_a or containment_b)
                verified_formula += disjoint or containment_a or containment_b
                frontier = {u for u in choices if not any(
                    v != u and all(l <= r for l, r in zip(v, u)) for v in choices
                )}
                assert frontier == {
                    (independent[0] + k, independent[1] + cap - k) for k in range(cap + 1)
                }
                for departure in set(range(m)) - set(p + q):
                    reduced = tuple(rank for i, rank in enumerate(row) if i != departure)
                    new_p, new_q = (tuple(i - (i > departure) for i in pair) for pair in (p, q))
                    assert effects(reduced, new_p, new_q) == choices
                done += 1
            assert primary["capacity"](raw, p, q) == [enumerated == verified_formula and enumerated]
    return done


def integer_checks():
    primary = snippets(ROOT / "readers/readers.py", {"pack", "dot"})
    secondary = snippets(ROOT / "readers/verify.py", {"exclude", "reject", "scalar"})
    done = 0
    for coeff in product(range(3), repeat=4):
        w, v = coeff[:2], coeff[2:]
        for cap in product(range(3), repeat=2):
            grid = list(product(*(range(x + 1) for x in cap)))
            attainable = [(primary["dot"](w, k), primary["dot"](v, k)) for k in grid]
            for left, right in product(range(10), range(-1, 11)):
                truth = any(x <= left and y >= right for x, y in attainable)
                search = primary["pack"](w, v, cap, left, right, Counter())
                assert (search is not None) == truth
                assert secondary["exclude"](w, v, cap, left, right) == (not truth)
                done += 1
    return done


def holdout_totals():
    def table(name):
        with (ROOT / "holdout" / (name + ".csv")).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        out = {(row["view"], row["entrant"]): row for row in rows}
        assert len(out) == len(rows) == 142
        return out
    freeze, evaluate = table("freeze"), table("evaluate")
    assert freeze.keys() == evaluate.keys()
    assert sum(int(row["observed"]) for row in evaluate.values()) == 284
    assert sum(int(row["affected"]) for row in evaluate.values()) == 43
    assert all(freeze[key]["directions"] == row["eligible"] for key, row in evaluate.items())
    fields = ("length", "detected", "exposed_pairs", "exposed_rosters", "possible_rosters", "inevitable")
    targets = {
        "fixed": (7877, 138, 14, 5, 13, 4),
        "exception": (7295, 227, 2, 2, 4, 0),
        "separate": (4075, 284, 0, 0, 0, 0),
    }
    for policy, goal in targets.items():
        for key, row in evaluate.items():
            assert row[policy + "_length"] == freeze[key][policy + "_length"]
            vals = [int(row[policy + "_" + field]) for field in fields]
            length, covered, exposed, any_exposed, some_optimum, all_optima = vals
            assert covered + exposed <= int(row["observed"])
            assert any_exposed == bool(exposed)
            assert all_optima <= any_exposed <= some_optimum <= int(row["affected"])
        total = tuple(sum(int(row[policy + "_" + field]) for row in evaluate.values()) for field in fields)
        assert total == goal
    return targets


if __name__ == "__main__":
    print(f"Endpoint/tie configurations and deletion invariance: {capacity_checks()}")
    print(f"Bounded integer feasibility problems: {integer_checks()}")
    print(f"Frozen evaluation totals: {holdout_totals()}")
