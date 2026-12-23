# Fixed-row reentry replay

This audit uses the twelve cleaned scPerturBench views in the frozen ICML Paper 3 analysis. Each of the 142 view–method occurrences is held out once. Its incumbent roster is reranked by competition ranking, then the held-out method is restored at its recorded positions in every case and metric. We compare insertion with all incumbents retained against insertion with either no incumbent exit or one incumbent exit. The latter includes the former. Both statements in a conflict must retain their endpoints, meet the original margin, and lose under the same exit and the same weights. Two directions may share an endpoint.

Use the same case panel within each view before and after each update. The primary loader uses the published metric weak orders, removes incomplete cases and excludes the CPA rows from the four genetic tables, exactly as in the frozen paper. Lower ranks are better, and ties use one plus the count strictly ahead. Pre- and post-update leads are the lead of a over b, measured as mean rank of b minus mean rank of a. We average cases equally and use the same metric weight vector before and after. The near-equal domain is 3u/4 + Delta/4, where u is equal weights. A direction qualifies at an old lead of at least a quarter rank, with a tenth of a rank as sensitivity. Weak counts post leads at most zero. Strict counts post leads below zero.

## Quarter-rank results

All counts sum occurrences in distinct old rosters. In a row, the eligible denominators apply to both update caps.

| Weights | Eligible directions | Jointly eligible pairs | Insertion-only marginal losses | Insertion-only simultaneous pairs | Insertion with up to one exit marginal losses | Insertion with up to one exit simultaneous pairs |
|---|---:|---:|---:|---:|---:|---:|
| Full simplex | 15,515 | 844,998 | 441 | 284 | 4,409 | 9,871 |
| Near equal | 10,761 | 439,596 | 42 | 9 | 787 | 457 |
| Equal | 8,355 | 273,762 | 2 | 1 | 13 | 5 |

Strict reversals give the same counts in this table. For the full simplex with up to one exit, one direction-by-update occurrence is weak-only, but that same direction reverses under another allowed exit. At equal weights all quarter-rank pair instances occur in genetic single top-5000. For example, when baseMLP reenters and nobody leaves, scouter over GEARS moves from 586/2181 to −17/727 and scouter over scELMo moves from 604/2181 to −38/2181.

At the tenth-rank threshold, simultaneous pair counts for insertion alone are 9,231, 546, and 4 for the full simplex, near equal, and equal weights, respectively. With up to one exit they are 73,653, 4,988, and 98. The strict and weak pair counts coincide again.

## Rerun

After the full replay, from the extracted root on Linux:

    bash reentry/replay.sh replay-full replay-reentry

The first argument is a directory containing inputs/. The second is a new working directory. The script checks that its regenerated outputs match the frozen CSV and JSON records. The optional native verifier uses GNU C++ with 128-bit arithmetic. Without a compiler the Python alternative takes longer.

The primary program computes strict-ahead counts and clips the weight simplex by the old qualification and post-update loss constraints. A strict loss is possible if each strict inequality is slack at some feasible vertex, since the mean of these vertices is simultaneously strict. The independent program reads the published CSVs with a separate loader, recomputes each old and new roster's competition ranks per case and metric, and verifies exact feasibility using simplex-edge intersections for one old qualifier and active-support enumeration for two old qualifiers and two post-update losses. At a vertex with k positive simplex coordinates, k−1 linearly independent non-simplex rows suffice to determine the ray on that support. A normalized positive cofactor vector gives the candidate; every remaining inequality is checked with integers.

- `totals.csv` aggregates over all old rosters and `views.csv` splits by view. `rosters.csv` gives per-old-roster counts and fingerprints of the exact union membership.
- `eligible_directions` counts directed claims qualifying under at least one old weighting. `eligible_direction_pairs` counts unordered pairs of distinct such directions. `jointly_eligible_direction_pairs` further requires a shared old qualifying weighting. `directed_candidates` counts all ordered pairs of distinct incumbents.
- `marginal_losses` and `simultaneous_pairs` count distinct directions and unordered direction pairs once within each old roster, taking the union over allowed exits. The pair requires one actual update, not two independently adverse updates.
- `updates.csv` gives exact-count and decision-set fingerprints for each actual update before taking unions. `eligible_direction_checks` and `jointly_eligible_pair_checks` are the corresponding eligible denominators restricted to surviving endpoints and summed over updates. `marginal_update_checks` and `simultaneous_update_checks` count positive decisions with their update multiplicity. There are 142 no-exit updates and 1,660 replacement updates.
- `witnesses.json` gives small deterministic examples, up to two for each margin, weight domain, sign rule, exit category, and outcome type. The weights and mean-rank gaps are exact. `verification.json` records the independent check, and `logs/` contains replay logs.

This is a retrospective census over the available views and held-out rows. Overlapping cases and recurring methods make the instances dependent. The counts characterize existential feasibility across allowed weights, not a probability of failure for users or future entrants. A replacement can include a withdrawal-driven loss, so replacement results do not isolate the effect of insertion. The experiment keeps every retained row's recorded order on the same cases fixed and makes no claims about rescoring or future cases.
