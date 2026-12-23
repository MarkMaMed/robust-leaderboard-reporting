# Final #51 with three fixed visible cuts

The 2025 Virtual Cell Challenge selected the Final top 50 for Generalist ranking. The three published Final scores at places 50 to 52 are strictly ordered. Holding those screening scores fixed, removing any displayed Generalist team admits Final #51. Restoring the team removes #51. This replay evaluates pairs of strict reversals among the other displayed teams under equal-weight competition ranks. It uses the same strict displayed aggregate and hidden-team separation assumptions as the existing screening audit. A lead of at least one quarter before restoration requires at least two integer rank-sum units. The reversal must be strict after restoration.

## Comparing the visible Final and Generalist ranks

Across the 25 teams shown on both boards, the Final and Generalist columns agree on all 300 pairwise comparisons for each of DES, PDS, and MAE, including ties at the archived precision. Numeric scores differ on 23, 21, and 25 rows, respectively. Putting the published Final #51 values alongside either column set gives the same three cuts (24, 17, 2). A cut counts distinct displayed levels at or ahead of that score.

The table gives the cut-preserving score interval on the **original** metric scale while holding published Generalist scores fixed. Increasing DES and PDS is better, so the lower endpoint is open and the upper endpoint closed. For decreasing MAE the interval is closed at the lower endpoint and open at the upper endpoint. This distinction follows from competition ranks. A tie with the entrant does not increase an incumbent's rank.

| Metric | Final #51 score | Stable score interval for #51 | Largest absolute score change on the 25 matched rows |
| --- | ---: | --- | ---: |
| DES | 0.171242637 | (0.121472154, 0.228304308] | 0.000123998 |
| PDS | 0.7074 | (0.7046, 0.7102] | 0.0007 |
| MAE | 0.119285662 | [0.085907735, 0.120807454) | 0.000003799 |

The exact decimals or fractions are in the source CSV and certificate. With displayed Generalist values held fixed, the largest **open symmetric** perturbation radii about #51's published Final values are approximately 0.049770483 DES, 0.0028 PDS and 0.001521793 MAE. More generally, orient both scores so that smaller is better. The signed gap must keep the original strict-predecessor indicator. A sufficient open bound is that the sum of the absolute perturbations of #51 and a displayed team be smaller than their original oriented gap magnitude. Applying that bound separately to both teams avoids treating two independent shifts as one. These statements describe which score changes would preserve the assumed cuts. The measured changes on the 25 overlapping teams give calibration context. The actual Generalist scores of #51 are unavailable, and the comparison supplies no bound on their changes.

## Nested screening models

Here only #51's three cuts relative to the 25 visible teams are fixed. Its other four cuts are free. All seven criterion placements for the 25 undisplayed incumbent teams remain free. Its position relative to the hidden teams can vary, since this calculation only asks about rank differences between displayed survivors. The earlier full proxy additionally fixes the hidden incumbents' first three scores to their published Final values.

| Visible Spearman DEG fill | Separately possible comparisons | Candidate pairs | Same cut and same completion, all 7 cuts free | Same cut and same completion, only 3 incoming cuts fixed | Same cut and same completion, 3 incoming cuts and hidden columns fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero | 283 | 1,602 | 6,871 | 1,009 | 796 |
| Last among visible rows | 271 | 1,464 | 6,679 | 910 | 717 |

The separate comparisons and candidate counts refer to the model with only three incoming cuts fixed. At least one common positive is possible for each of the 25 restorations under both missing-score conventions. Exact event-key comparisons verify nested subsets. Fixing only the incoming cuts removes 5,862 and 5,769 events. Fixing the hidden proxy columns additionally removes 213 and 193. The count describes the union of feasible events, and different events may require different hidden worlds. The construction makes no claim about a historical withdrawal or the physical feasibility of all joint score vectors.

## Exact replay

Run the following from a directory containing these three files. Python 3.9 or newer is sufficient. Replace the example relative path with the root of the original anonymous artifact.

```bash
python3 -B cuts.py --bundle ../.. --verify certificate.json
python3 -B cuts.py --bundle ../.. --output regenerated.json
```

The script verifies the pinned snapshot extracts' ordinal agreement, imports the existing standard-library verifier in the artifact's `screen/` directory, and reuses its archived full-rank worlds. The restored sum gap for displayed places `a < b` is at least `b - a` under the strict order model. Given the fixed cuts, the verifier enumerates all obtainable pairs of signed shifts over the remaining metric cuts. It rejects a pair if no joint shift can overcome both minimum gaps and provide both two-unit pre-restoration leads. For every accepted pair, a reused world attains both minimum gaps simultaneously, and the script directly re-ranks the same two 50-row rosters with the same replacement row. Thus the possible-pair count is exact under the stated assumptions.

The certificate records all possible events and their before and after margins, with one-based displayed team places and zero-based world indices into `screen/zero.json` and `screen/last.json`. It records hashes of the source extracts and the previous screening certificates, plus the exact comparison of event sets. It also records the complete candidate and exclusion count for each restoration.

[Organizer summary of the 2025 challenge](https://arcinstitute.org/news/virtual-cell-challenge-2025-wrap-up) · [Official 2025 leaderboard](https://virtualcellchallenge.org/2025#generalist)
