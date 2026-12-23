"""Compare the compiled maximum independent set search with exhaustive subsets."""

from itertools import combinations
from pathlib import Path
from random import Random

from run import solve_graph


rng = Random(248013)
solver = Path("replay-templates/independent").resolve()
settings = (0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0)
tests = 0
limited = 0
for m in range(1, 14):
    for probability in settings:
        for rep in range(3):
            graph = {(a, b) for a, b in combinations(range(m), 2) if rng.random() < probability}
            edge_masks = [(1 << a) | (1 << b) for a, b in graph]
            expected = max(
                mask.bit_count() for mask in range(1 << m)
                if not any(mask & edge == edge for edge in edge_masks)
            )
            for cap in (0, 1, 1000000):
                picked, upper, _, _ = solve_graph(solver, m, graph, cap)
                if not len(picked) <= expected <= upper:
                    raise RuntimeError(f"Failed bound on {m} vertices, cap {cap}")
                if cap == 1000000 and (len(picked) != expected or upper != expected):
                    raise RuntimeError(f"Failed exact optimum on {m} vertices")
                limited += upper != len(picked)
            tests += 1
print(f"Exhaustive subsets agree on {tests} graphs; {limited} limited runs retained a valid gap.")
