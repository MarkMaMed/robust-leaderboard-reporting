# Template coverage of observed simultaneous losses

Across the 284 observed entry-only pair events under all metric mixtures, a fixed incumbent template generates the same two losses in 138 cases (48.6%). Allowing a different template on one dataset covers 227 cases (79.9%). Both claims use the same starting roster, entrant profile and common metric weights. The weights may differ between the actual restored row and the hypothetical template row. If one common weight vector must make both claims fail under each insertion, the counts are 130 and 212.

| Weight domain | Weight condition | Observed pair events | Fixed | At most one exception | At most two exceptions | Any templates by dataset |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Full simplex | May differ across insertions | 284 | 138 | 227 | 253 | 260 |
| Full simplex | Match across insertions | 284 | 130 | 212 | 244 | 253 |
| Near equal | May differ across insertions | 9 | 3 | 7 | 8 | 9 |
| Near equal | Match across insertions | 9 | 3 | 7 | 7 | 8 |
| Equal | May differ across insertions | 1 | 0 | 0 | 1 | 1 |
| Equal | Match across insertions | 1 | 0 | 0 | 1 | 1 |

These are retrospective event-coverage counts. The denominator in each domain is the count of observed events from restoring the held-out method at its recorded weak-order positions. Each event is a view, held-out method and unordered pair of two distinct directed comparisons. The two directions may share an endpoint. The event denominators 284, 9 and 1 come from 43, 3 and 1 of the 142 starting rosters. The corresponding published denominators of 844,998, 439,596 and 273,762 count all comparison pairs jointly qualifying before insertion. The fixed and one-exception graph counts of 3,165 and 6,188 in the paper use the twelve full rosters and are separate calculations.

All releases are entry only. The case panel remains fixed before and after insertion and averages complete cases equally. The metric-weight domains are the full simplex, the near-equal simplex with all weights at least 3/(4g) for g criteria, and the equal point. Each claim qualifies at an old lead of at least a quarter rank. Both leads must become nonpositive under one entrant and one common metric-weight vector. All observed pair events also admit strict reversals. A hypothetical template ties a retained method on every case and criterion of its assigned dataset. A fixed template uses one retained method across all datasets. A cap of k exceptions permits at most k datasets to use templates other than one common default. The templates on exception datasets may differ from one another. The smallest such k for a given profile is the dataset count minus the number assigned to its most frequent template.

In the full simplex with separate weights for the two insertions, the minimum exception counts are 0 for 138 events, 1 for 89, 2 for 26, 3 for 6, and 6 for 1. No assignment of a retained template to each dataset covers the remaining 24. Under matched weights the respective counts are 130, 82, 32, 6 and 1, with 2 more requiring 4 exceptions and 31 uncovered. Choosing profiles after observing losses measures whether the placement family can produce those failures. It gives no estimate of future-entrant accuracy or the frequency of failures.

## The equal-weight event

Restoring baseMLP on genetic single top-5000 erases the old leads of scouter over GEARS (586/2181) and scouter over scELMo (604/2181). The actual post-insertion leads are −17/727 and −38/2181. A hypothetical entrant that follows scELMo except on Frangieh and Replogle_K562essential, where it follows GEARS, produces −29/1454 and −67/2908 at the same equal weights. No fixed or one-exception profile covers this event.

## Replay

The script requires Python 3.10 or newer and NumPy. It uses the twelve pinned public scPerturBench rank tables obtained via the anonymous artifact's full replay. It also works with those same twelve input CSVs without that artifact. The input SHA-256 manifest uses paths relative to the directory containing inputs/. When the frozen artifact is available, pass its reentry/updates.csv to compare the observed event memberships against the original replay.

    cd /path/to/extracted-anonymous-artifact
    python3 -B capture/run.py --inputs replay-full/inputs \
        --output replay-capture --reference reentry/updates.csv --verify
    cmp capture/output/summary.csv replay-capture/summary.csv
    cmp capture/output/events.csv replay-capture/events.csv
    cmp capture/output/rosters.csv replay-capture/rosters.csv
    cmp capture/output/verification.json replay-capture/verification.json

Use the actual subdirectory name in the extracted package if it differs from capture/. The output directory must be new. Omit --reference to run from the public CSVs alone. The three CSVs remain byte-identical, and verification.json records zero frozen decision-hash checks. From the directory containing the downloaded inputs/, run sha256sum -c /path/to/capture/input_sha256sums.txt to verify the source tables.

- output/summary.csv gives the coverage and minimum-exception distribution by view and across all views.
- output/events.csv identifies each observed event, both claims, the criterion ordering, an exact observed witness, the minimum exception count, and one exact profile and weight witness when covered. Divide weight integers by their sum. A blank exception count means no assignment of retained method templates by dataset covers that event under its specified weight condition. The matched-weight mode means the recorded template weight vector is also a witness for the actual insertion. The separately printed observed weight vector is one representative strict observed witness.
- output/rosters.csv records the observed counts and decision hashes for each view, entrant, weight domain and weak or strict sign rule. output/verification.json records verification counts.

## Exact decisions

The primary calculation uses strict-ahead count tensors. Removing the held-out row subtracts the number of cases where it strictly preceded each retained row. For a template insertion, each retained row gains one competition-rank position exactly where the template strictly precedes it. The per-dataset changes add. All arithmetic for weights and feasibility uses Python integers. Count tensors and rank sums use integer NumPy arrays on the bounded input.

Two old qualification inequalities and, for matched weights, two observed-loss inequalities clip the domain simplex. To construct its vertices, enumerate coordinate supports. For a support of size s, enumerate s−1 independent tight rows, form their cofactor ray, and check all inequalities exactly. A candidate template gives two linear loss forms on this region. Their image is the convex hull of the projected vertices. The image meets the nonnegative quadrant if a projected vertex lies there or a chord reaches it from opposite sign quadrants. To see completeness, move any feasible point in the positive diagonal direction until it hits the hull boundary. In two dimensions that boundary point belongs to a segment or a vertex. Comparisons of the relevant products test chord intersections with integer arithmetic.

For larger caps, exact search enumerates possible defaults and template changes. A template can be discarded within a dataset when another choice with no greater exception cost gives at least as much slack for both losses on every old vertex. For each projected loss coefficient independently, the largest remaining increments achievable within the cap give an upper bound. Combining these bounds can overestimate coverage, so failure of the bound safely excludes all completions. The search also tests independent choices per dataset without a cap, which bounds the minimum finite cap. All decisions use comparisons of exact integers.

The replay matched 852 frozen weak and strict decision hashes. With --verify, the separate implementation rebuilt ranks by sorting each expanded weak order, generated feasible polytopes by exact edge clipping, and checked the fixed and one-exception decisions for all 588 event-and-weight-condition combinations by testing 212,696 individual labeled profiles without branch-and-bound pruning. It directly reranked the witnesses for all 294 observed events across domains and all 532 covered event-and-weight-condition combinations. A separate full enumeration checked the capped search on 180 small generated instances.

