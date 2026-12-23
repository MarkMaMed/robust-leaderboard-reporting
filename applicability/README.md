# Concrete applicability of no-anchor reporting lists

This supplementary audit covers the 12 primary scPerturBench views, the stored maximum-size lists for a quarter-rank margin, and every withdrawal of zero, one, or two models per view. It compares the reported list sizes with the number of statements that a reader can apply at a particular weighting and release. The common-weight policy permits at most one surviving sign loss per view, withdrawal, and choice of weights. The across-readers policy permits at most one surviving direction with any sign-loss witness for the same view and withdrawal, even when readers can use different weights.

## Equal weights

| Weight family used to select the list | Policy | Listed | Meet the original margin | Endpoints absent | Tied or reversed | Still valid |
|---|---|---:|---:|---:|---:|---:|
| Full simplex | All eligible | 1,380 | 750 | 248 | 2 | 500 |
| Full simplex | Zero loss | 569 | 366 | 182 | 0 | 184 |
| Full simplex | One loss at common weights | 927 | 528 | 219 | 0 | 309 |
| Full simplex | One loss across readers | 687 | 414 | 193 | 0 | 221 |
| Near equal | All eligible | 958 | 750 | 248 | 2 | 500 |
| Near equal | Zero loss | 742 | 646 | 244 | 0 | 402 |
| Near equal | One loss at common weights | 875 | 716 | 247 | 0 | 469 |
| Near equal | One loss across readers | 800 | 679 | 246 | 0 | 433 |

For each row and view, the table selects the withdrawal leaving the fewest valid statements for that list. At equal weights every selected policy has the same valid count under an endpoint-only selector that maximizes missing statements. The all-eligible comparator instead leaves 502 valid under the endpoint-only selector and 500 under the joint minimization. Across other withdrawals at equal weights, the all-eligible comparator can lose up to three surviving directions summed over views, and the near-equal common-weight list can lose one. The other five selected lists have no equal-weight tie or reversal in any capped release.

The full-simplex common-weight list activates 528 of 927 statements at equal weights (57.0%). At its worst release per view 41.5% of active statements lose an endpoint, leaving 309 valid (33.3% of the list, 41.2% of the 750 qualifying directions, and 18.6% of the 1,660 ordered pairs). The near-equal list activates 716 of 875 (81.8%) and loses 34.5% of those to absent endpoints, leaving 469 valid. The corresponding zero-loss policies leave 184 and 402 valid.

## Criterion extremes and deterministic interior weights

The full-simplex extremes put all weight on one criterion. For the near-equal family the extremes put three quarters on the equal-weight allocation and the remaining quarter on one criterion. Across separately chosen per-view extremes, the full-simplex common-weight list activates a summed 480–586 statements, and worst-release valid counts sum to 268–359. Averaged over all extreme choices within each view and then summed, these releases have 546.83 active directions, 221.17 absences, 0.42 strict sign losses, and 325.25 valid statements. The near-equal ranges are 671–742 active and 425–493 valid, with means of 714.67 active, 246.58 absent, 1.75 strict sign losses, and 466.33 valid.

The interior diagnostic uses 16,384 deterministically scrambled Sobol draws per view and family. It maps sorted uniform breakpoints to simplex weights and applies the near-equal affine map as appropriate. Breakpoints use a dyadic grid, and all margin, tie, and sign tests use exact homogeneous integers. The draws illustrate a uniform-volume reference over each family and carry no empirical claim about reader choices.

| Weight family | Policy | Mean active | Mean endpoint absences | Mean strict reversals | Mean still valid | Sampled 5th–95th percentile valid |
|---|---|---:|---:|---:|---:|---:|
| Full simplex | All eligible | 758.29 | 247.08 | 4.00 | 507.21 | 493–520 |
| Full simplex | Zero loss | 370.06 | 183.22 | 0.00 | 186.84 | 178–195 |
| Full simplex | One loss at common weights | 532.89 | 220.24 | 0.48 | 312.17 | 301–323 |
| Full simplex | One loss across readers | 418.59 | 195.56 | 0.01 | 223.02 | 214–232 |
| Near equal | All eligible | 752.64 | 247.36 | 4.86 | 500.41 | 490–510 |
| Near equal | Zero loss | 644.21 | 242.45 | 0.00 | 401.76 | 392–411 |
| Near equal | One loss at common weights | 716.14 | 247.00 | 1.51 | 467.63 | 458–477 |
| Near equal | One loss across readers | 677.38 | 244.62 | 0.64 | 432.12 | 422–442 |

The selected worst-valid releases produced zero surviving ties in the interior samples. For the common-weight policy, endpoint absences and strict reversals remove respectively 41.33% and 0.091% of active full-simplex statements, or 34.49% and 0.211% for near equal. As shares of qualifying statements that still have both endpoints, reversals account for 0.155% and 0.321%, respectively. The means and percentiles sum the corresponding scenario counts across views, allowing different model departures and independently seeded weights. They describe the stored lists and the specified diagnostic. They establish neither global extrema over weights nor confidence intervals.

## What the list counts establish

The denominator of 1,660 consists of both orientations of all 830 unordered method pairs, with entries in different views counted separately. In the full simplex, eligibility includes both orientations for 553 pairs and one orientation for 274. The 927-list contains both orientations for 259 pairs and one for 409, representing 668 distinct view-pairs. Near-equal eligibility includes both orientations for 141 pairs, and the 875-list includes both for 86 pairs and one for 703. A positive quarter-rank threshold permits at most one orientation at any concrete weighting.

The list optimum measures the number of eligible conditional directions a curator can issue while bounding sign losses among surviving endpoints. A given reader can check only the directions meeting the original margin under that reader's weights and having both endpoints present. Endpoint absence makes statements inapplicable. The 927-list still raises valid equal-weight coverage from 184 to 309 in the adverse-release audit. Fixed-size lists tied at the optimization optimum can differ in realized coverage. This audit uses the stored list in each view and does not optimize a concrete-weight or availability objective. Weight choices, departures, publication frequency, and probabilities of sign losses in practice require separate evidence.

## Reproduce

The primary implementation uses NumPy and SciPy and depends on the stored rank-count arrays and policy certificates. The raw verification additionally uses pandas.

~~~sh
python3 applicability/audit_applicability.py \
  --results results --output applicability --sample-power 14
python3 applicability/verify_raw.py \
  --inputs replay-full/inputs --results results --fixed applicability/fixed_weights.csv
~~~

- `fixed_weights.csv` records all 2,304 fixed-weight scenarios, their count decompositions, and the named releases selected by each criterion.
- `sampled_weights.csv` reports per-view and summed draw means, quantiles, and pooled fractions.
- `direction_applicability.csv` includes both orientations, policy membership, number of draws where the original lead qualifies, and number of draws where some capped departure permits a surviving tie or reversal.
- `verify_raw.log` records independent reranking of all allowed releases from the source weak orders for the fixed-weight results.

Release selectors are no withdrawal, most active claims with an absent endpoint, fewest active claims still valid, and most sign losses among surviving active claims. Ties between releases are resolved by the first one evaluated, starting with no withdrawal, then increasing cardinality and stored model order. The report treats a surviving tie as a sign loss. Blank fractions have a zero denominator.


## Additional exact utility check

`python3 applicability/verify_utility.py` checks 72 weighted independence optima on the 24 common-weight conflict graphs. Utilities are the exact volume of each qualifying halfspace, length with volume as a tie breaker, and the indicator for equal-weight qualification. The integer certificate scales the utilities exactly and greedily peels off weighted cliques before branching. These optimizations concern expected qualification before departure. The empirical table above uses the stored unweighted lists.
