# One profile shared across readers

The two release rules considered here use the full simplex, one addition and no exit. A fixed template copies all recorded positions of one incumbent. With one exception an alternate template may be used on one entire dataset. All claims on each board face one profile. Unlike the per-reader calculation in blocks/, the two weight vectors for an across-reader failure may differ.

For each profile and direction use q = 4 times the original summed lead vector minus the number of cases and b = the new summed lead vector. A reader exists if some coordinate with nonnegative q has nonpositive b or if some i,j with q_i positive and q_j negative have b_j q_i ≤ b_i q_j. These are the vertices of the simplex intersected with the qualification halfspace. The code checks both the enumerated products and a separate extremal-ratio test with signed overflow guards. A profile induces a clique on all directions that can lose. The union graph gives the across-reader test. The primary solver returns a list and a second executable proves there is no larger independent set.

The observed profile on each withheld model is evaluated on a roster without that model. In each trial the template library is built from the other models only. The actual positions appear only in the test for an observed conflict. The chosen list is determined by the training graph. This is a retrospective calculation. It does not remove selection of the analysis after inspecting the data.

## Reproduction

Run after the main full replay from the top of the artifact. The script builds both C++ executables under the output directory and writes a JSON graph and optimal list for each view and each held-out trial. It also stores the observed conflicts for the held-out trials.

    python3 -B reader_templates/correlated.py --bundle . --inputs replay-full/inputs --output replay-correlated --workers 4
    cmp reader_templates/all.csv replay-correlated/all.csv
    cmp reader_templates/held.csv replay-correlated/held.csv

The all.csv common columns are per-reader maxima from blocks/output/views.csv. All new length columns are across-reader maxima. Edges include a surviving tie as a failure. Counts in held.csv are over roster-specific comparisons. A direction qualifying for one reader may fail for a different reader only if it also qualified for the latter. The captured column tests whether the same pair appears in the across-reader graph. Captured pairs need not use the original weights of the observed failure. The exposed column counts observed conflicts retained in the selected list, and violations indicates a nonempty intersection.

The per-view maxima in this calculation and in blocks/ are never optimized over a combined cross-view graph.

## Independent reconstruction and choice among optima

Keep the generated graphs in replay-correlated. The next checks run on the same frozen cases and use the held-out positions only for evaluation. All commands below are from the archive root. Keep assertions enabled.

    python3 -B reader_templates/verify.py --bundle . --inputs replay-full/inputs --output replay-correlated --work replay-ties --workers 4
    cmp reader_templates/ties.csv replay-ties/ties.csv
    cmp reader_templates/alternate_exception.json replay-ties/alternate_exception.json
    python3 -B reader_templates/check_observed.py --inputs replay-full/inputs --graphs replay-correlated --work replay-ties
    python3 -B reader_templates/check_six.py --inputs replay-full/inputs --graphs replay-correlated --work replay-ties
    python3 -B reader_templates/count.py --graphs replay-correlated --work replay-ties
    cmp reader_templates/frequencies.csv replay-ties/frequencies.csv
    python3 -B reader_templates/verify_ties.py --graphs replay-correlated

The verifier checks each profile graph, selected list and upper bound, then tests whether some or every longest list contains a pair of failures at the measured profile. The six archived alternatives include witnesses of the original order and the weights that make each comparison fail. The direct check also produces strict qualification and reversal witnesses. The same two policies have 24 and 6 trials with at least one violating optimum. No trial forces a violation on every optimum.

We count all longest lists using disjoint branches on the first selected neighbor in a closed neighborhood. The independent check uses inclusion and exclusion at a high-degree vertex, checks every simple graph on five labeled vertices against enumeration, then compares the 284 triples of optimum length, count and exposed count. The estimated quantity is exact for uniform selection from the optima of each training graph with its own measured restoration. It is not an incident rate for future updates. On the full views 14,102 template configurations represent 14,042 distinct within-view placements. On the 142 reduced rosters these counts are 166,540 and 166,300.
