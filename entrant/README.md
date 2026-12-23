# One-correction reports under simultaneous withdrawals and additions

This exploratory audit uses the twelve cleaned primary Virtual Cell views and paper's quarter-rank original lead cutoff. A claim counts as a failure only if its two old endpoints remain, its original lead at the shared weights is at least 1/4, and the lead after the release is nonpositive. Each view is optimized separately. No incumbent is anchored.

| Weights | Eligible directions | Changes allowed | Zero-correction list | One-correction list | Conflict edges |
| --- | ---: | --- | ---: | ---: | ---: |
| Full simplex | 1,380 | One exit | 1,021 | 1,261 | 378 |
| Full simplex | 1,380 | One addition | 204 | 404 | 33,355 |
| Full simplex | 1,380 | One exit and one addition | 193 | 365 | 39,410 |
| Near equal | 958 | One exit | 918 | 948 | 15 |
| Near equal | 958 | One addition | 507 | 616 | 4,065 |
| Near equal | 958 | One exit and one addition | 480 | 580 | 5,306 |

Every cap is “up to.” The joint cap includes exit only, addition only and no change. One newcomer is represented by one complete set of case-by-criterion score placements shared by all claims in a release. Its positions may vary arbitrarily across cases and criteria. It may tie old scores. Every tie placement has the same incumbent competition-rank effects as a strict placement immediately after the tied group because only strictly better scorers contribute. A newcomer placed last everywhere realizes no change in incumbent ranks.

## Exact edge test

For each claim pair and each exit choice, use the common halfspace for each original lead and keep the recorded weak orders of the surviving incumbents. For one case and criterion, the incumbent rank increments are determined by the cut taken by the newcomer through the distinct endpoint score levels. Include the cut before all endpoints. A cut gives one two-coordinate contribution vector made of values -1, 0 or 1. One cut must serve both claims. Endpoint survival makes this cut set independent of any withdrawn nonendpoint.

Within any one incumbent order the adverse movement of a pair is either zero or has a fixed sign. A nondominated set has at most two points, separated by (1,−1). Sum the leftmost points for each criterion and count how many cases have a second minimum. Every integer number of these cases can switch to the other point, giving the entire frontier.

Each box of these integer choices is first tested for fractional feasibility using the two separately best effects and the invariant sum of the two gaps. A feasible fractional point alone never adds an edge. The search accepts an integral witness or bisects a nontrivial range, with exact terminal checks.

An edge exists exactly when some common roster change, entrant and weighting erase the two qualified leads together. The largest independent set is therefore the largest one-correction list. The zero-correction list contains every individually unbreakable claim. We separately reconstruct the entrant's explicit threshold in every cell for each saved edge witness, recompute the competition-rank comparisons and check the original lead cutoff. The verifier also replays individual failures, compares the single-exit edges to the archived deletion graphs, and independently proves the upper bound for each reported list by clique partitions and exact branching. Its small fixtures enumerate all weak-order-allowed entrant sums and independently intersect the weight halfspaces using rational active boundaries. A synthetic test isolates a fractional entrant mixture that produces no valid integral witness.

## Independent-position relaxation

The relaxation gives each claim its own independently chosen entrant position in every case and criterion while keeping the same departure and weights. It minimizes each of the two contribution vectors separately, then checks the two qualification and two loss halfspaces. This relaxes the adversary's constraint. It yields an edge superset and makes the reporting policy conservative, with no change in individual certificates.

| Weights | Changes | Exact edges | Relaxed edges | Exact maximum list | Relaxed maximum list |
| --- | --- | ---: | ---: | ---: | ---: |
| Full simplex | Addition | 33,355 | 37,862 | 404 | 364 |
| Full simplex | Exit and addition | 39,410 | 41,088 | 365 | 333 |
| Near equal | Addition | 4,065 | 4,894 | 616 | 591 |
| Near equal | Exit and addition | 5,306 | 5,896 | 580 | 561 |

## Replay

Install numpy and pandas, using the versions in the bundle requirements. The raw public performance CSVs are required because the archived pairwise count tensors alone lack within-case information about joint entrant placements. Obtain the original 12 files using the bundle's documented full replay. If the bundle root contains the resulting `replay-full/inputs` folder, run from that root:

    bash entrant/replay.sh "$PWD" "$PWD/replay-full/inputs"

The second argument may instead be the absolute path to an existing inputs directory with the same files. For a short smoke test append `--tags chemical_combo_100 --spaces simplex`. The replay places staging links, cache, results, and all intermediate data under this audit directory. The per-view witness files are gzip-compressed JSON; witnesses store one homogeneous criterion weight vector, the exit index (-1 for none), and per-criterion entrant contributions. Indices refer to each file's incumbent names and eligible pairs. The summary files are `views.csv`, `totals.csv`, `relaxed_views.csv` and `relaxed_totals.csv`.

The newcomer is a mathematical score envelope over this fixed archive. Arbitrary score placements may be incompatible with a particular learning model or with dependencies among the criteria. No observation about the performance or likelihood of a real entrant follows. No old score or case is revised, and the analysis uses only one freely placed newcomer per release. Integer checks are exact on the supplied archived orders, with no assessment of possible upstream rank data errors.


## Merged frontiers

After the full replay, from the artifact root run the following command. The full 12 views and both domains are needed for this check.

    (cd replay-full && python3 ../entrant/frontier_check.py)

The independent grouped routine adds nondominated points from identical case profiles. It matches the unit-step algorithm on 304,034 criterion frontiers. Tiny fixtures also check 256 tuples of four endpoint levels and all 343 ordered triples of the resulting seven frontiers. These tests check the frontier routine. Completeness of the graph follows from exhausting or safely pruning all integer alternatives.

Run `python3 entrant/sparse.py` for the polynomial support-four decision test, direct small-case comparison and the four-incumbent hardness construction. The test implements a uniform baseline plus free mass. The negative result concerns a different input domain with prescribed binary integer weights normalized by their sum. Run `python3 entrant/tight_verify.py` for the four-case lower bound. Both are included in the ordinary offline replay.

## Shared fractional placements and independent checks

The full replay in the top-level README runs nonedges.py, nonedge_controls.py and fraction.py. See NONEDGES.md for the independent exclusion test. From replay-full, run python3 ../entrant/nonedge_controls.py for the known-conflict controls. From the same directory python3 ../entrant/fraction.py checks the 7,604 extra edges in the separate-position relaxation against the shared fractional inequalities, recomputing all applicable exit choices. No extra edge is fractional-feasible. This comparison uses archived differences between graphs.

## Nonuniform baselines and further checks

The generic decision and rounding algorithms are in projected.py. Its decide function takes the two original qualification slacks f and h and the post-entry gaps x+k and y-k for integer vectors 0 <= k <= c. Supply rational weights q and the free mass rho. The bracket function takes an additional positive tolerance. It allows an unresolved band. Use strings or exact rationals for fractions. These routines concern a pair for a fixed withdrawal, separate from optimizing a whole list.

From the bundle root run python3 entrant/project_test.py for exact projection, enumeration, rounding and reduction checks. Run python3 entrant/verify_perturbation_no_margin.py for the near-uniform fixed-radius reduction. The older center.py also checks the equal-count counterexample. Run python3 entrant/midranks.py for the tie variant. These are correctness tests and are included in the offline replay.

The entry and optional withdrawal experiment at equal weights is in live.json. The full replay runs equal_live.py to optimize equal-weight coverage and verify_live.py to reconstruct the relevant edges and exclusions from the original orders. These two scripts optimize the worst number of valid reports at equal weights over all admissible lists, without a length constraint. A simple comparison of list lengths does not prove the coverage result.

The standalone certificate verifier in ../entrant_certificate/ proves optimal lengths even if some unneeded edges of the conflict graph are omitted. It proves the lower bound on a proposed list and the upper bound using witnessed conflicts. The slower census in ../census/ addresses a different unit, one case at a time.

## Maximum length first

A second analysis uses longest_live.py, verified from raw ranks with verify_longest.py and stored in live_longest.json. The extra constraint requires the respective maximum list length. A claim that does not qualify at equal weights still contributes to total length and has to satisfy the graph constraints. Only equal-weight qualifying claims enter the coverage quotas. Exact infeasibility of a larger quota is checked jointly with the length requirement. The ordinary full replay computes and checks both experiments.

| Weights | Change | Shared with free length | Separate with free length | Shared at max length | Separate at max length |
|---|---|---:|---:|---:|---:|
| Simplex | Entry | 288 | 281 | 286 | 269 |
| Simplex | Entry and optional exit | 183 | 178 | 173 | 168 |
| Near equal | Entry | 569 | 566 | 565 | 562 |
| Near equal | Entry and optional exit | 427 | 419 | 423 | 416 |

The 'Weights' column concerns robustness for list selection. All coverage values count qualifying comparisons remaining valid at equal weights in the worst allowed update, summed over independently optimized views.
