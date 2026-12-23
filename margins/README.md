# Half-budget sensitivity to the qualifying lead and tie rule

The audit uses the 12 cleaned scPerturBench views, the full metric-weight simplex, one or two withdrawals, and an anchor budget of half the methods rounded down in each view. The original lead must be at least τ. A loss has a surviving lead at or below zero for `ties_fail` and a negative surviving lead for `strict_reversal`. The original per-criterion competition ranking rule is used under both policies.

For each view and withdrawal, the search branches over individually feasible directions and clips the weight simplex by both inequalities using homogeneous integer coordinates. For strict reversals, it first clips by the weak closure. A strict inequality is feasible on the common intersection if it is positive at a vertex. All required strict inequalities can hold together exactly when each has such a vertex in this intersection. Their convex average is feasible for every inequality and positive for every required strict inequality. An inequality that is tight at every vertex kills the branch. The search prunes when the selected count plus the number of feasible remaining candidates cannot beat the incumbent. All threshold, boundary, and witness predicates are exact. A separate axis-and-edge test verifies the individually feasible direction sets, and a direct reconstruction of the original and surviving competition ranks verifies all common-weight witnesses and their exact rational leads.

For each anchor mask, U is the union count of achievable individual losses across allowable releases, and J is the largest common-weight loss across those releases. Every half-budget mask is enumerated. Single-objective ties use the smallest numeric mask over the sorted names, with the first name in the least significant bit. The best opposing objective among tied optima is a separate statistic. The `*_then_*_opt` witness columns give the smallest mask after optimizing both ordered objectives.

`views.csv` gives counts, ranges across tied optimal anchor masks, selected anchors and joint witnesses for each of 96 view-policy combinations. `totals.csv` sums objectives across the 12 views, with policies and withdrawals allowed to differ by view. The count columns for masks give sums across the views. Each `*_witnesses.json` file gives all withdrawal-level direction lists, exact weights and lead fractions for both tie rules and all four margins. The witness's original and surviving leads follow that order. The weights follow the archived Rank column order in each view and normalize by their sum.

Both rules have the same individual direction sets and joint maxima for every audited withdrawal. The exact 0.25 tie-failure replay agrees with all 972 archived simplex withdrawal scenarios and all 12 half-budget anchor rows. The extrema below aggregate per-view extrema over tied optima. Certificate cost is the increase in U when selecting J-optimal anchors.

| τ | J over U optima | J optimum | U over J optima | U optimum | Certificate cost | Views with disjoint optima |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 51–52 | 32 | 381–532 | 346 | 35–186 | 8 |
| 0.26 | 38–41 | 30 | 339–479 | 313 | 26–166 | 6 |
| 0.30 | 29–31 | 25 | 229–382 | 210 | 19–172 | 4 |
| 0.50 | 8–10 | 6 | 31–92 | 28 | 3–64 | 2 |

