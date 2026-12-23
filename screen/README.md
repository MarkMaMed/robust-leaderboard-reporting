# Independent verification of the Arc 2025 screening certificates

From the artifact root, run both checks with Python 3.9 or newer. The scripts use the standard library.

```sh
python3 screen/verify.py
python3 screen/verify_proxy.py
```

Both commands read their JSON files from `screen/` and the public Generalist CSV from `public_board/`. The proxy verifier additionally reads `public_board/final50.csv`. Run the proxy script beside `verify.py`. The optional `--screen` flag points to alternate JSON locations. Use `--certificates` with the proxy script if the two proxy JSON files are in a separate directory.

## Screen and reversal

Remove a single displayed Generalist team from Final eligibility and admit Final #51 to fill the 50th place. Restore the team, remove #51, and recompute scores on the restored 50 teams. A pair of other displayed teams strictly reverses if its before-restoration winner leads by at least 2/7 and its after-restoration winner ranks strictly ahead of it. The checker fixes the seven-way equal-weight competition-rank rule, all public within-metric orderings including ties, and the strict published Generalist order. The 25 unshown teams finish below the 25th displayed team in each complete-rank witness. Each event is an unordered pair of directed comparisons sharing one removed and restored team. All its endpoints are among the 24 visible survivors. The same hidden world and incoming #51 placement serve both comparisons within a positive event. Different events may use different worlds.

Use zero imputation for missing displayed entries in the main result. The additional last convention puts missing values tied after all observed scores within the 25 displayed rows. Both allow unknown ordinal placements relative to unshown teams, including #51. In the three-column proxy those three score columns instead use the specified Final values, and missingness treatment continues to apply to the displayed Generalist entries.

A full-world certificate contains 50 competition-rank rows. Both checkers recompute the competition ranks, check consistency with the public visible orders and ties, and check the strict 25-team displayed order and its separation from the unshown teams. The cutoff metadata connects the remove-and-replace rule to the public Final screen. This verification treats the shipped CSVs and cutoff metadata as its input.

## All seven incoming orders unknown

For ordered displayed indices `a < b`, let the restored lead of `a` be the rank sum of `b` minus that of `a`. It is at least `b-a` under the strict displayed order and integral ranks. Deleting team `e` subtracts its strict-predecessor indicator from each surviving endpoint. Admitting #51 adds its own strict-predecessor indicator. Each incoming cut lies before the first visible tier, between two visible tiers, or after the last tier. Choosing an incoming score tied with a tier gives the same strict-predecessor indicators as placing it immediately after that tier.

The checker computes every joint effect by summing the paired cut increments across the seven columns, retaining all reachable pairs. If none offsets both lower bounds on restored leads and supplies both required two-unit before leads, the event is impossible in every allowed full world. For a supplied positive event, the verifier embeds the supplied cuts in a validated 50-row world, re-ranks the two actual rosters, and directly checks both reversals. It also verifies the individually possible comparisons and their number of candidate pairs. Those candidate counts group individually possible comparisons, with the hidden world potentially varying between the two comparisons. The comparison without #51 uses the actual 49-row roster. Its bound drops the incoming increment.

| Missing convention | Complete worlds checked | Individual comparisons | Individually eligible joint candidates | Actual common positives | Excluded candidates |
|---|---:|---:|---:|---:|---:|
| Zero | 34 | 775 | 11,724 | **6,871** | 4,853 |
| Last among displayed rows | 24 | 764 | 11,393 | 6,679 | 4,714 |

Each convention yields 2 individual comparisons and 0 joint events in the no-replacement control. The same comparison reverses when either team #2 or #25 is restored. Round-trip results are in `results.txt`.

## Three incoming and hidden columns fixed by Final-score proxies

For the three fixed columns, retain the displayed teams' Generalist scores and use the published Final scores for #51 and the 25 unshown teams. The other four columns remain ordinal unknowns. The checker recomputes all three fixed rank columns from exact decimal fractions, verifies their matches in all 50-row worlds, and explicitly re-ranks the positive witnesses using the actual fixed #51 scores.

The exact joint cut enumeration applies to the four unknown columns, with the three fixed contributions included. For candidates surviving that check, the negative proof uses 26 nonnegative integer multipliers. The first 24 multiply the required consecutive displayed rank-sum differences minus one. The last two multiply the two required comparisons between the allowed upper gap and the actual displayed gap. These 26 expressions are all nonnegative in any feasible world. The verifier splits their weighted sum into the known baseline and the contributions from unshown teams. In each unknown column, one unshown team's weighted increment is at most the largest over all cuts for that column. Multiplying each maximum by 25 and adding the baseline yields an upper bound. A strictly negative bound excludes the candidate. A proof for larger allowed gaps also excludes the same endpoint pair at smaller gaps. All recorded integer proof vectors are checked individually, and every negative event is checked against all its feasible cut effects.

| Missing convention | Worlds checked | Individually eligible joint candidates | Actual common positives | Excluded by joint cuts | Excluded by integer bounds |
|---|---:|---:|---:|---:|---:|
| Zero | 20 | 1,602 | **796** | 593 | 213 |
| Last among displayed rows | 28 | 1,464 | 717 | 554 | 193 |

All 135 zero and 115 last integer exclusion vectors verified and were used. Round-trip results are in `proxy_results.txt`.

