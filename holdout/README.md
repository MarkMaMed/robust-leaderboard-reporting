# Testing a list before a measured row is restored

This is a retrospective analysis of the 142 old rosters, designed after reading the original reentry results. Each calculation uses the same archived case panel. The full roster is used to fix case completeness. The selector receives no held-out positions. It builds the entire graph using only the remaining methods and their orders. See PLAN.md for the decision rules. This is a conditional replay of measured rows. The order of model appearance is hypothetical.

| Placement policy | Total selected | Observed pairs covered by graph | Pairs exposed by chosen lists | Rosters exposed by chosen lists | Some optimum exposed | Every optimum exposed |
|---|---:|---:|---:|---:|---:|---:|
| Follow one incumbent | 7,877 | 138 | 14 | 5 | 13 | 4 |
| Allow one dataset exception | 7,295 | 227 | 2 | 2 | 4 | 0 |
| Independent adverse positions | 4,075 | 284 | 0 | 0 | 0 | 0 |

The last three columns count rosters among 142. There are 284 distinct jointly failing pairs in 43 old rosters at the quarter-rank threshold with all metric mixtures. A pair is exposed when both directions appear on a list and the actual restoration violates both at some common qualifying weights. Each row of this table sums separate optimization problems over overlapping inputs. Coverage in the third column allows different witnessing weights for the model and observed entrant. The companion capture experiment tests common weights across insertions too. The independent comparator bounds risk by allowing different placements, an intentionally conservative policy.

## Reproduction

After a full replay, from the artifact root on Linux with g++, Python and NumPy:

    bash holdout/replay.sh . replay-full/inputs replay-holdout 4

The script invokes two solvers from the templates and blocks directories. Both check the bound on every independent set problem. The reserve of empirical comparisons is evaluated only after saving the first-stage solutions and verifying their hashes. Output includes the frozen old graphs and lists, the realized conflicts and the optimum witness for each augmented or forced problem. To compare lists exactly use the same standard library for std::mt19937 and bitsets. Summaries are stored in freeze.csv and evaluate.csv. The frozen diagnostic does not use a future-aware tie breaker.

## Checking every optimum

Write G for a hypothetical policy graph and H for the graph produced by the recorded restoration. Both have the same vertices. A maximum list is free of simultaneous observed losses exactly when it is independent in the union. All maximum lists are exposed if the union optimum falls strictly below that of G. In the fixed model the total drop is six. For each empirical edge absent from G, force both endpoints, remove their closed neighborhoods, and solve the residual problem. Reaching the old optimum with those two vertices included proves exposure for at least one maximum list. The two tests determine the endpoints of the possible roster counts without sampling ties. They use hindsight and are diagnostics. In particular, a zero in the final column says a safe maximum list exists for each separate restoration. It gives no rule for picking it in advance.

## Verification

The template tests independently clip and reconstruct the common eligibility region, then check every pair allowed by the separate-position upper graph. Every positive pair is checked by direct integer dot products. Every negative is checked by a second algorithm using projected vertex products. The graph of observed pairs is computed anew on all eligible directions, and its counts agree by roster with reentry/rosters.csv. The independent capture experiment agrees on the two model intersection counts. The archived primary solver selects a largest list using the same vertex ordering and fixed tie procedure in every policy. The second solver uses a complement coloring bound. Numerical guards are specific to these inputs.

