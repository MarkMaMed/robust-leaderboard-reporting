from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import json
import numpy as np
from recompute import table


def total(rows, *keys):
    return tuple(sum(float(row[k]) for row in rows) for k in keys)


def expected(label, actual, target):
    assert np.allclose(actual, target, rtol=0, atol=1e-8), (label, actual, target)
    print(label, actual, flush=True)


audit = table("audit")
primary = audit[:12]
assert all(not row["tag"].startswith("ae_") for row in primary)
external = audit[12:]
expected("archive scope", total(primary, "n", "m"), (8670, 142))
expected("external", total(external, "n", "m", "pairs", "fail", "one"), (725, 28, 76, 5, 0))
expected("verification masks", sum(1 << int(row["m"]) for row in audit), 132736)
for margin, expected_totals in {"1/10": (1406, 1175, 141), "1/2": (1326, 937, 94),
                                "1": (1228, 608, 55), "2": (1057, 178, 21),
                                "mid": (1388, 1121, 125)}.items():
    expected(margin, total(primary, margin + "_total", margin + "_fail", margin), expected_totals)
expected("strict", total(primary, "strict"), (1108,))
expected("full protection greedy", total(primary, "greedy"), (127,))

half_csv = [row for row in table("coverage") if not row["tag"].startswith("ae_") and 2 * int(row["k"]) == int(row["m"]) - int(row["m"]) % 2]
for family, totals in {"uniform": (750, 741, 741.3, 748, 749), "near": (958, 768, 763.5, 850, 889),
                       "simplex": (1380, 655, 640.8, 809, 854), "extension": (1354, 637, 622.4, 788, 833)}.items():
    rows = [r for r in half_csv if (r["space"] == family or (family == "extension" and r["space"] == "simplex" and r["tag"] != "chemical_combo_100"))]
    counts = total(rows, "N", "top", "random", "greedy", "optimal")
    expected("coverage " + family, counts[:2] + (round(counts[2], 1),) + counts[3:], totals)
    if family == "simplex":
        expected("greedy matches optimum", sum(row["greedy"] == row["optimal"] for row in rows), 5)

more = [row for row in table("more") if not row["tag"].startswith("ae_")]
expected("forced residual, h2h, additions", total(more, "simplex_residual", "simplex_hflip", "uniform_hflip",
                                                  "simplex_add", "uniform_add"), (475, 659, 20, 1176, 48))

sweep = [row for row in table("sweep") if not row["tag"].startswith("ae_")]
for rho, result in {1: 46, 5: 64, 10: 80, 50: 109, 75: 121, -2: 128, -5: 86, -10: 50}.items():
    expected("rho or relative " + str(rho), total([row for row in sweep if float(row["rho"]) == rho], "opt"), (result,))
expected("both and one-way", total([row for row in sweep if float(row["rho"]) == 100], "b", "bf", "u", "uf"),
         (1106, 1053, 274, 56))

for label, target in {"slices": (82, 11571, 9514), "trim": (4, 470, 418)}.items():
    rows = [r for r in table(label) if r["family"] == "simplex"]
    expected(label, (len(rows),) + total(rows, "pairs", "at_risk"), target)
    if label == "trim":
        expected("trimmed m and anchors", total(rows, "m", "opt"), (48, 42))

transfer = [r for r in table("transfer") if r["space"] == "simplex"]
expected("transfer", total(transfer, "N", "optimal", "min", "max"), (502, 333, 269, 276))
paths = table("paths")
expected("path cases", len(paths), 115)
for slack, count in ((0, 54), (1, 34), (9, 0)):
    rows = [r for r in paths if int(r["slack"]) == slack and r["space"] == "simplex" and not r["tag"].startswith("ae_")]
    # Some rows only save a subset of requested slack values.
    if len(rows) == 12:
        expected("paths slack " + str(slack), total(rows, "released"), (count,))
        if slack == 0:
            expected("paths tables with positive release", sum(int(r["released"]) > 0 for r in rows), 10)
if all(int(r["maxloss"]) <= 9 for r in paths if r["space"] == "simplex" and int(r["slack"]) == 0):
    print("path: all saved simplex maxloss values at most 9")

cpa = table("cpa")
expected("maintenance", (len(cpa), round(max(abs(float(row["original"])) for row in cpa), 3)), (3, 0.109))
uniform = table("uniform")
expected("submargin strictly ordered", sum(float(r["margin"]) < 0.25 for r in uniform), 80)
expected("submargin strict reversals", sum(float(r["margin"]) < 0.25 and int(r["strict"]) > 0 for r in uniform), 31)
departure = defaultdict(list)
for row in table("departure"):
    departure[row["tag"]].append(float(row["departure"]))
expected("departure range", (round(min(map(min, departure.values())), 5), round(max(map(min, departure.values())), 3)), (0.00517, 0.309))

practice = table("practice")
for family, values in {"simplex": (49152, 3057, 35038444, 4077), "near": (49152, 3006), "cases": (49152, 78)}.items():
    rows = [r for r in practice if r["family"] == family and float(r["t"]) == 0.25]
    expected("simulation " + family, total(rows, *("draws", "any", "eligible", "lost")[:len(values)]), values)

frontier = [row for row in table("frontier") if not row["tag"].startswith("ae_") and int(row["cost"]) == int(row["m"]) // 2]
expected("frontier range", tuple(round(f(map(lambda r: float(r["ceiling"]), frontier)), 3) for f in (min, max)), (0.307, 1.007))
p = RESULTS = Path("results")
policy = json.loads((p / "policy_genetic_single_5000.json").read_text())
d = dict(((row["a"], row["b"]), row) for row in policy["claims"])
assert d["scGPT", "linearModel"]["certified"]
close = Fraction(d["scGPT", "linearModel"]["min_after"])
assert close >= Fraction("0.0528")
print("scGPT over linearModel exact minimum", close, float(close), flush=True)
C = np.load(p / "genetic_single_5000.npz")["C"]
names = policy["names"]
delta = C[:, names.index("baseMLP")] - C[:, names.index("scGPT")]
w = np.array([0, 85599, 18353, 0])
surviving = [names.index(name) for name in policy["chosen"] + ["scFoundation", "scGPT"]]
before = Fraction(int(w @ delta.sum(1)), int(w.sum()) * 2181)
after = Fraction(int(w @ delta[:, surviving].sum(1)), int(w.sum()) * 2181)
expected("scGPT over baseMLP example", (float(before), round(float(after), 3)), (0.25, -0.415))

