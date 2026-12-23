# Equal-weight coverage after withdrawal

Each view publishes one list before weights or departures are observed. A direction qualifies for the equal-weight reader if its original mean rank lead reaches 0.25. It remains valid after a release if both endpoints remain and the reranked equal-weight lead is strictly positive. Each release can delete zero, one, or two methods. The guarantee permits at most one surviving sign loss, including ties, for every release and every common weight in the selected domain.

| List policy | Full simplex listed | Full simplex qualified | Full simplex worst valid | Near-equal listed | Near-equal qualified | Near-equal worst valid |
|---|---:|---:|---:|---:|---:|---:|
| All eligible | 1,380 | 750 | 500 | 958 | 750 | 500 |
| Safe | 569 | 366 | 184 | 742 | 646 | 402 |
| Stored largest list | 927 | 528 | 309 | 875 | 716 | 469 |
| Largest list with optimal survival | 927 | 532 | 314 | 875 | 716 | 470 |
| Stored equal-qualification optimum | 907 | 550 | 327 | 874 | 717 | 469 |
| Minimum-degree greedy | 922 | 529 | 309 | 875 | 716 | 469 |
| Qualification-priority greedy | 909 | 546 | 324 | 873 | 717 | 469 |
| Greedy by marginal survival | 895 | 536 | 318 | 870 | 714 | 467 |
| Optimal survival | 905 | 550 | 331 | 874 | 717 | 470 |

The all-eligible comparator exceeds the one-loss budget. Counts sum per-view values across the 12 views, and each view can face a different worst release. The full-simplex survival optimum raises the stored list’s guarantee by 22, from 309 to 331, and the exact fixed-size optimum by 17, from 314 to 331. The near-equal optimum gains one and can achieve 470 at either 874 or 875 listed directions. The 875-direction optimum has 716 equal-weight qualifiers, versus 717 in the 874-direction survival optimum.

At the worst release in each view, endpoint absences account for all losses from qualification to validity in both survival-optimal lists. They sum to 219 under the full simplex and 247 near equal. Across other releases, the near-equal survival-optimal list can lose one surviving direction at equal weights. The full-simplex survival-optimal list has zero surviving equal-weight losses on all audited releases.

## Objectives and baselines

The common-weight conflict graph joins two directions if one release and one weight can make both qualify on the original roster and then tie or reverse when both endpoints remain. Independence is equivalent to the one-loss budget over the entire domain. Let \(x_p\) select direction \(p\) and \(A_{Dp}\) indicate that it is valid at equal weights in release \(D\). The optimizer constrains \(x_p+x_q\le1\) for every conflict and \(z\le\sum_p A_{Dp}x_p\) for every release. It lexicographically maximizes \(z\), equal-weight qualification before deletion, then list length. The solver supplies a feasible list at the last tie. The fixed-size comparator imposes the archived optimal list length in each view before maximizing survival and then qualification. The qualification-first comparator instead maximizes qualification, then survival, then length. It reaches the same three objective values in every view as the survival-first comparator. The improvements over stored equal-coverage lists come from resolving their qualification ties by survival.

Minimum-degree greedy repeatedly selects the remaining direction with fewest remaining conflicts and removes its neighbors. The qualification-first greedy gives qualifying directions priority, then uses minimum degree. The survival greedy ranks prospective single additions by the resulting minimum valid count over releases, then the sum of valid counts over releases, then minimum degree. Greedies resolve remaining ties by direction order and always use the same conflict graph. When reporting the minimizing release, tied releases are resolved by cardinality and then model order.

## Reproduce

With the project inputs and bundle layout, run `bash live/replay.sh . replay-full/inputs` from the project root. A third argument can set the output directory. Uses GNU-compatible C++17 and Python with NumPy, pandas and SciPy. [The candidate lists](solutions.json), [per-view scores](views.csv), [totals](totals.csv), and [integer proof counts](proof.json) are retained.

The verifier separately reranks the source weak orders for every release, computes the equal-weight validity matrices, and enumerates all possible common-weight conflict pairs using the bundled integer simplex-boundary enumerator. The 1,968 release-view-domain evaluations include no deletion in each domain and reproduce all 3,931 conflict edges. It checks the identity, feasibility, worst deletion and full score decomposition of each list. The integer certificate derives a lower quota of one above each reported stage value while keeping earlier stage values as lower quotas. To reject this system, it partitions the remaining conflict graph into cliques and upper-bounds each quota by the number of cliques that intersect it. Inconclusive branches include or exclude a direction, and the inclusion branch removes its neighbors and updates all affected quotas. An isolated direction can always be added because the quotas are lower bounds. The proof ruled out improvement in all 216 stages over 35,195 integer search states. The verification is independent of the numerical optimizer.

