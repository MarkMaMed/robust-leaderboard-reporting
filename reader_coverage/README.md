# Worst-case equal-weight coverage under entry

We compare the per-reader and across-reader one-loss guarantees on twelve public rank tables. Both rules use a single entrant placement and the same optional exit. An edge in the per-reader graph requires the two losses at a common qualifying weight vector. An edge in the across-reader graph permits a separate qualifying vector for each loss. The edge tests range over the indicated weight domain. Coverage always uses the equal-weight vector.

## Results

The main result uses the full simplex and allows one entrant and one optional exit. Maximizing list length yields 365 per-reader reports and 218 across-reader reports, a gap of 147. Maximizing worst-case equal-weight coverage yields 183 and 126, a gap of 57 (38.8% of the length gap). Requiring a longest list under each rule yields 173 and 125, a gap of 48 (32.7% of the length gap). The unconstrained-coverage gap is positive in all twelve views. It is positive in eleven views and zero in one when each rule must attain its own longest list. Each total sums twelve view-specific optima.

| Weight domain | Release | Max length, per/across | Max coverage, per/across | Max coverage among longest lists, per/across |
| --- | --- | ---: | ---: | ---: |
| Full simplex | Entry | 404 / 228 | 288 / 208 | 286 / 208 |
| Full simplex | Entry and optional exit | 365 / 218 | 183 / 126 | 173 / 125 |
| Near equal | Entry | 616 / 534 | 569 / 534 | 565 / 534 |
| Near equal | Entry and optional exit | 580 / 513 | 427 / 390 | 423 / 390 |

The reported units are valid directional comparisons. Original qualification requires a lead of at least one quarter of a rank. A valid direction has two surviving endpoints and a strictly positive lead after the release. A post-release tie counts as a loss. The near-equal domain has lower weight bound 3/(4g) for each of g criteria. The full and near-equal domains are each applied per view.

## Optimization and verification

For each permitted exit D, let A(D) be the directions that qualify originally at equal weights and survive D. Let R(D) consist of directions in A(D) that an entrant can erase at these weights. An entrant tied to a direction's trailing method in every cell attains its minimum lead. An entrant last in every cell leaves the incumbents' leads unchanged, including when there is no entry. On an independent set S, the worst valid count at D is |S ∩ A(D)| minus one if S ∩ R(D) is nonempty. This identity follows from the single-loss guarantee and the fact that at least one erased direction is achievable whenever S intersects R(D).

To impose a lower coverage quota t, each set A(D) with one member of R(D) removed must contain at least t chosen directions. An exit with empty R(D) contributes the quota directly on A(D). The length-free search may discard directions that fail to qualify at equal weights. The longest-list search includes them in its length quota. Each graph's certified maximum cardinality determines that quota.

The optimizer proposes a list with SciPy. The raw-order verifier independently rebuilds competition ranks, discovers the equal-weight qualification masks, and scores a last-place entrant and one entrant tied to every possible survivor for every permitted exit. Each selected common-weight list has its nonedges independently certified from the raw ranks. The two-reader graph checker independently rebuilds the across-reader graphs, validating 164,360 positive edge occurrences and excluding 5,114 withdrawal contexts for 1,332 additional separate-position edge occurrences. The common-graph checker validates 44,716 distinct positive witnesses within view and domain across the two update policies. It checks 39,410 witness occurrences for the main full-simplex entry and optional-exit comparison. Clique partitions and integer branching exclude a list longer than the stated maximum and rule out one more unit of coverage in each objective. These checks cover 96 combinations of view, domain, release policy and reader guarantee.

## Reproduction

Use Python 3.12 or newer with the packages listed in requirements.txt. The artifact contains the archived graph certificates, the rank-count matrices used by the optimizer, the source URLs and SHA-256 digests for the twelve public ranking tables, and the expected run outputs. The public inputs can be fetched from their pinned source or copied from an existing local directory. For an offline replay supply the directory as the second argument.

```bash
python3 -m pip install -r requirements.txt
bash replay.sh replay
bash replay.sh replay-offline /path/to/public/ranking/csvs
```

The replay compares published and regenerated tables, then checks the regenerated solution, coverage lower witnesses and integer upper bounds. It also validates the archived solutions from the raw rankings. Multiple optimal lists can give the same objective values. Results are in `results/views.csv`, `results/totals.csv`, `results/solutions.json` and `results/verification.json`. Direction indices are zero-based positions in the matching graph's `pairs` array. Exit and tie indices are zero-based positions in the common graph's `names` array. Index −1 denotes no exit or last-place insertion, respectively.
