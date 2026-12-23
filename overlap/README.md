# Which conflicts require separate reader weights

For the full simplex, a quarter-rank qualification margin, and one entrant with an optional exit, 32,860 conflicts appear only in the across-reader graph. Of these, 10,390 (31.62%) have disjoint qualification regions. The other 22,470 (68.38%) have intersecting qualification regions and still require different reader weights to fail together. A boundary point counts as intersection because the qualification threshold is weak.

## Counterfactual graphs

Each result sums separate optima across 12 views. The counterfactual graphs start with the archived per-reader graph and insert one class of across-reader-only edges.

| Graph | Maximum length | Equal-weight maximin coverage | Coverage among longest lists |
|---|---:|---:|---:|
| Per-reader | 365 | 183 | 173 |
| Add only the edges with disjoint qualification regions | 302 | 183 | 168 |
| Add only the edges with intersecting qualification regions | 239 | 126 | 117 |
| Across-reader | 218 | 126 | 125 |

The disjoint edges reduce maximum length by 63 when added first and by 21 when added after the intersecting edges. The intersecting edges reduce maximum length by 126 when added first and by 84 when added after the disjoint edges. These are separate graph optimizations. The maximum-length restriction also changes the feasible list length, so its coverage result can increase after adding edges.

Two directions that are both eligible at equal weights share a witness to qualification. Consequently, adding disjoint-qualification edges leaves the graph induced by the equal-weight-eligible comparisons unchanged. In all four tested settings, adding just the intersecting class reproduces the across-reader unconstrained equal-weight coverage.

## Other settings

The shorthand D indicates insertion of disjoint edges and O indicates insertion of intersecting edges. Each outcome cell uses the graph order per-reader, +D, +O, across-reader.

| Domain and release policy | Disjoint edges | Intersecting edges | Length | Equal-weight coverage | Coverage among longest lists |
|---|---:|---:|---|---|---|
| Full simplex, entrant only | 10,165 | 27,636 | 404 / 332 / 249 / 228 | 288 / 288 / 208 / 208 | 286 / 272 / 200 / 208 |
| Near-equal, entrant and optional exit | 1,397 | 4,344 | 580 / 563 / 521 / 513 | 427 / 427 / 390 / 390 | 423 / 426 / 381 / 390 |
| Near-equal, entrant only | 1,346 | 4,476 | 616 / 590 / 545 / 534 | 569 / 569 / 534 / 534 | 565 / 568 / 524 / 534 |

The near-equal domain uses rho = 1/4.

## Exact checks and reproduction

The archived rank comparison tensors give the integer qualification form for each direction at the quarter-rank margin. The checker tests intersection by evaluating the second form on the qualifying axes and edge crossings of the simplex clipped by the first form. It also checks each added edge after swapping the forms and using the inequality for pairs of opposite sign types. For near-equal weights, it substitutes the uniform floor plus one quarter of a free simplex weight before applying these tests.

The checker uses the archived same-reader and across-reader graph certificates as its starting point. It independently checks the direction order and the edge partition, proves all 192 longest-list upper bounds, and checks both coverage targets in each case. Selected lists are checked by direct equal-weight renewal of the roster from the archived rank-comparison counts. Integer quota bounds exclude a larger objective.

Run from the project root with the frozen bundle, Python with NumPy and SciPy, and a C++17 compiler.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B overlap/check.py \
    --bundle . \
    --output replay-overlap \
    --workers 2
python3 -B overlap/test_overlap.py
~~~

The run writes the per-view table and totals, plus 48 JSON certificates recording the class of each added edge and the maximizing lists. The main run exited successfully. The synthetic tests include boundary-only intersections and 500 random cross-checks against fractional vertices.

