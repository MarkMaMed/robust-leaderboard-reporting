from collections import Counter
from copy import deepcopy
from gzip import open as gzip_open
from itertools import product
from json import load
from pathlib import Path

import numpy as np

from nonedges import DOMAINS, minimum_effect_sum, raw_ranks, rerank, separation, verify_view


profiles = list(product(range(1, 5), repeat=4))
ranks = np.array(profiles)[:, None, :]
pairs = ((0, 1), (2, 3))
for i, (a, b, c, d) in enumerate(profiles):
    def effect(t, x, y):
        return int(t < 2 * y) - int(t < 2 * x)
    # Represent each possible strict insertion as an odd threshold.
    expected = min(effect(t, a, b) + effect(t, c, d) for t in range(1, 10, 2))
    if minimum_effect_sum(ranks[i:i+1], *pairs)[0] != expected:
        raise RuntimeError(f"Unmatched cut on ranks {(a, b, c, d)}")
print(f"All {len(profiles)} four-endpoint weak-order profiles match direct strict cuts")

strict = np.array([[1, -2], [-1, 2], [0, -1]])
touching = np.array([[1, -2], [-1, 2], [1, -2]])
if not separation(strict) or separation(touching):
    raise RuntimeError("Integer separators disagreed on strict exclusion or exact touching")
print("Exact weight boundary preserved, strictly infeasible control certified")

controls = Counter()
for tag in ("cellular_iid_100", "cellular_ood_5000", "genetic_combo_100", "genetic_single_5000"):
    base, size = tag.rsplit("_", 1)
    ranks, names, incomplete = raw_ranks(Path(f"inputs/{base}_performance_top{size}.csv"), tag)
    totals = rerank(ranks)
    for domain in DOMAINS:
        with gzip_open(Path(__file__).parent/f"{tag}.{domain}.json.gz", "rt") as stream:
            record = load(stream)
        for policy in ("addition", "both"):
            for categories in ("entrant", "withdrawal_and_entrant"):
                if policy == "addition" and categories != "entrant":
                    continue
                applicable = [
                    (p, q)
                    for p, q, d, _, points in record["results"][policy]["witnesses"]
                    if points is not None and (d == -1) == (categories == "entrant")
                ]
                if not applicable:
                    raise RuntimeError((tag, domain, policy, categories))
                for p, q in applicable[:2]:
                    mutated = deepcopy(record)
                    if policy == "both":
                        mutated["results"]["addition"]["chosen"] = [p]
                        mutated["results"]["addition"]["one"] = 1
                    mutated["results"][policy]["chosen"] = [p, q]
                    mutated["results"][policy]["one"] = 2
                    try:
                        list(verify_view(mutated, tag, domain, ranks, names, incomplete, totals))
                    except ValueError as exc:
                        if "no integer separation" not in str(exc):
                            raise
                    else:
                        raise RuntimeError(f"Known edge passed as nonedge: {tag}, {domain}, {p}, {q}")
                    controls[domain, categories] += 1
print("Inserted stored graph-edge positive controls all rejected", dict(controls), sum(controls.values()))
