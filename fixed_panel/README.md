# Fixed reference-panel comparison

The twelve cleaned primary views contain 8,670 case occurrences and 142 model positions. Each view uses its original competition ranks, with incomplete cases and the documented genetic CPA exclusions handled by the bundle. The comparison keeps the full-board eligibility rule and asks whether each originally qualifying direction stays strict at every qualifying weight.

| Scoring policy | All metric mixtures | Equal weights |
| --- | ---: | ---: |
| Fixed panel, exact half budget per view | 1,002 / 1,380 (72.6%) | 749 / 750 |
| Dynamic ranks, exact half budget and unlimited withdrawals | 854 / 1,380 (61.9%) | 749 / 750 |
| Dynamic ranks, exact half budget and up to two withdrawals | 1,034 / 1,380 (74.9%) | 750 / 750 |
| Frozen original ranks | 1,380 / 1,380 | 750 / 750 |

Each half-budget row optimizes separately for its scoring rule and weight family and uses 70 model positions in total. Under all mixtures, the fixed panel preserves 148 more directions than unlimited dynamic retention, with higher coverage in nine views, lower coverage in two, and a tie in one. The two-withdrawal dynamic policy certifies 32 more directions than the fixed half-panel under its narrower withdrawal policy. Its cap-two guarantees end when the cap is exceeded. The fixed and unlimited dynamic optima at equal weights each miss one direction and those misses occur in different views.

Allowing panels smaller than the half budget raises fixed-panel coverage to 1,003 under all mixtures, because six references in genetic combination top-5000 can preserve 108 directions where seven preserve 107. At equal weights the optimum stays at 749. Under all mixtures, the equal-size top-ranked panels preserve 817, and the mean over all exact-half panels summed across views is 828.89. The deterministic unlimited dynamic optima preserve 834 directions when reused as fixed panels. The deterministic fixed optima certify 649 under unlimited dynamic reranking.

## Scoring and comparison

For each case and criterion, the fixed-panel rank of a method is one plus the number of panel references that strictly beat it. The method may be in or out of the panel. Endpoint methods count as references only if selected. Equal raw ranks contribute zero to the count. The score of every method is unchanged by departures outside the panel, conditional on the case ranks and reference scores remaining fixed. As in the dynamic comparison, every claim is conditional on both endpoints being present.

Let C[g,i,k] count the cases in which reference k strictly beats method i on criterion g. For a over b, the vector of rank-sum gaps on the full board is the sum over all k of C[:,b,k] - C[:,a,k]. For the fixed panel, take the same sum over just its references. Divide the weighted rank-sum gap by the number of cases. A direction qualifies at the weights where the original full-board gap reaches one quarter rank. At each such weight the projected gap must be strictly positive. A projected tie fails and each direction contributes at most once per view.

The program checks the eligible simplex vertices and exact intersections with edges crossing the quarter-rank plane. It tests all gaps at these points with homogeneous integer coordinates. It independently clips by the proposed gap being nonpositive and checks that no clipped point meets the original threshold. At equal weights the summed criterion gap is tested at a single point. All 27,748 exact-half candidate panels, summed across the twelve views, are tested per weight family. Ties among optimal masks are resolved by the smallest binary mask with lexicographically sorted names. The program also checks every smaller panel to obtain the at-most-half result.

Dynamic ranks use all survivors as references after every change. The program enumerates survivor masks, tests original directions with both endpoints present, and uses a subset transform on failing withdrawal masks to find all anchor masks that admit a failure. It checks the unlimited result for every anchor mask and eligible direction against the positive-removal cover formula. Per-view counts, numbers of optimal masks and selected masks match archived coverage for both unrestricted-weight and equal-weight unlimited dynamics. The unrestricted-weight cap-two results match the corresponding archived bounded output. Equal-weight cap-two coverage is independently calculated here.

## Interpretation

A short fixed panel changes the scoring rule at adoption. Its lost directions can be lost before anyone withdraws, even though subsequent departures outside the panel leave the new scores unchanged. The dynamic objective measures withdrawals while continuing to score against the currently eligible roster. The optimized fixed panels use the full published orders to select references, so the results describe these views and do not estimate performance on new cases, new methods or changes to panel scores. Related views share underlying settings.

The frozen original baseline directly republishes the historical scores computed against all 142 cleaned reference positions. It therefore preserves every eligible original direction, conditional on the endpoint rows being displayed, even if one of the historical references later becomes invalid. A frozen score can still include that reference's contribution, so its guarantee is about the archived comparison. Removing an invalid panel reference and recomputing scores requires reassessing coverage. There is no recommendation to treat an invalid reference as currently eligible.

