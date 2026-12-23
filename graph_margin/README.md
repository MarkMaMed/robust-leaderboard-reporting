# Exact full-simplex reporting lists under four margins

The analysis uses the 12 cleaned views, no anchors, the full weight simplex including its boundary, and every release with one or two withdrawals. A directed claim applies only when both endpoints survive and its original weighted lead is at least the given margin. A same-reader conflict requires one weight vector witnessing both failures on one release. An across-readers conflict requires one release on which each direction can fail, with its own weight vector allowed.

## Maximum sizes and graph changes

All entries sum independently computed quantities over the 12 views. Both tie rules give the same feasible direction sets **and** the same feasible shared-weight pair sets on every audited release at every margin. The across-readers graphs therefore match as well. A strict reversal uses negative survivor lead. A surviving tie also counts as failure under the weak rule.

| Original lead | Eligible | Zero possible failures | Shared-weight maximum | Change from 927 | Across-readers maximum | Change from 687 | Shared-weight edges | Across-readers edges |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 1,380 | 569 | 927 | 0 | 687 | 0 | 3,685 | 16,257 |
| 0.26 | 1,377 | 587 | 942 | +15 | 711 | +24 | 3,301 | 14,662 |
| 0.30 | 1,372 | 672 | 1,016 | +89 | 793 | +106 | 2,148 | 9,674 |
| 0.50 | 1,326 | 1,050 | 1,235 | +308 | 1,131 | +444 | 229 | 1,103 |

| Original lead | Eligible directions removed vs 0.25 | Shared-weight edges removed | Across-readers edges removed | Feasible shared-weight pair–release incidences |
| ---: | ---: | ---: | ---: | ---: |
| 0.25 | 0 | 0 | 0 | 11,812 |
| 0.26 | 3 | 384 | 1,595 | 10,294 |
| 0.30 | 8 | 1,537 | 6,583 | 5,940 |
| 0.50 | 54 | 3,456 | 15,154 | 367 |

A higher margin shrinks each pair's feasibility region and may remove entire vertices from the eligible set. The shared-weight optimum for genetic_single_100 falls from 112 at 0.25 to 111 at 0.26. The across-readers optimum for genetic_single_5000 falls from 88 at 0.26 to 87 at 0.30. The aggregate optima increase over the four margins.

## Frozen 0.25 lists

The archived exclusions determine these lists. The analysis leaves all direction identities fixed and reevaluates applicability and losses at the indicated margin. A direction that cannot qualify at any weight never applies. The worst counts take the maximum over views and releases. In the across-readers worst count, each failed direction may use a different weight vector on the same release.

| New margin | Eligible in archived 927 list | Worst same-reader failures | Worst across-readers failures | Views/releases permitting any failure in 927 list | Eligible in archived 687 list | Worst across-readers failures |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 927 | 1 | 12 | 786 | 687 | 1 |
| 0.26 | 924 | 1 | 11 | 756 | 684 | 1 |
| 0.30 | 919 | 1 | 10 | 586 | 680 | 1 |
| 0.50 | 873 | 1 | 3 | 124 | 637 | 1 |

The threshold increase preserves the original one-correction guarantee because it only removes failure opportunities from the fixed list. The observed agreement between the two tie rules also holds for both fixed lists. A globally eligible direction can qualify for some weights and remain inapplicable for others or become inapplicable if an endpoint withdraws.

## Exact checks

For a direction a → b, let F be the vector of full-rank total gaps (b minus a) and H be the vector of surviving-rank total gaps (a minus b). Let n be the number of cases and τ = p/q. For a nonzero, nonnegative homogeneous weight vector w, the qualifying condition is w ⋅ (qF − pn) ≥ 0, with pn subtracted separately from every coordinate. Failure requires w ⋅ H ≥ 0 under tie failure and w ⋅ H > 0 under strict reversal. Every direction satisfying the original threshold at a simplex vertex is included in the eligible graph universe. A linear original gap attains its maximum at a simplex vertex, so this screen is exact.

For each release, the independent C++ enumerator tests all individually eligible surviving directions and all pairs of weakly feasible individual directions. It normalizes the slice by the sum of the weights. At a vertex with s positive coordinates, s−1 restricted boundary rows can be selected with independent coefficients, since fixing the zero coordinates and the weight sum takes the other equalities. This yields the active support bounds of three for one direction and five for a pair. The checked signed minors recover a ray on each such support and check every inequality. A weakly feasible slice contains a vertex. Each strict survivor row must be positive at some slice vertex. When every such row has a positive vertex, the convex average of those vertices is positive in all strict rows, since every vertex lies in the weak closure. This proves completeness for both policies, including weights on the simplex boundary. Four two-criterion checks cover individual tie-only feasibility, strict feasibility that requires averaging, simultaneous tie-only feasibility of directions that are individually strict, and incompatible failures. The bound on the input integer coefficients gives a dot-product magnitude at most 5 × 4! × (10⁷)⁵ = 1.2 × 10³⁷, within signed 128-bit arithmetic.

The Python replay independently constructs edge witnesses by exact clipping, then evaluates their exact rational original and surviving leads directly from the rank totals. The unit of the witness weights is an arbitrary positive common factor. A shared edge stores one witness for its two directions. An across-readers edge stores a separate witness for each direction on the same release. The replay also checks the existing margin archive's individual sets and reconstructs every archived joint witness's full broken list and reported exact leads. For the baseline, it compares the resulting graphs to the archived graph edge sets and checks the archived exclusions and edge witnesses.

A direction list permits at most one failure exactly when it is independent in the corresponding graph. Two failures produce an edge, and an edge in a selected list supplies the release and weight witness for two failures. The replay checks the chosen list against every edge and uses the bundled exact include-or-exclude proof with bitset clique partitions to rule out a larger set for both graphs in each configuration. The production search supplies the baseline incumbent. At other thresholds, HiGHS with presolve disabled supplies a candidate list and serves only as a candidate generator. The exact integer proof establishes the upper bound. Isolated vertices are selected before solving the induced graph on the edge endpoints.

## Reproduce and inspect

Requires Bash, GNU-compatible C++17 with signed 128-bit integers, and Python with NumPy, pandas and SciPy. From the artifact root after the full replay, run the following commands.

~~~sh
bash graph_margin/replay.sh . replay-full/inputs
~~~

The script and C++ source can also be copied to another audit directory. The first argument points to the intact bundle, and the optional second argument points to the original rank CSV directory. The audited run used both arguments, reconstructed each cleaned tensor from the CSVs and checked it against the bundle. Omitting the second argument replays all graph and list checks from the bundled tensors. The tensor-only rerun reproduced every CSV and the compressed certificate byte for byte. The build, caches and output stay in the audit directory.

- [views.csv](views.csv) and [totals.csv](totals.csv) give exact list sizes, graph counts, release-level incidences and search diagnostics. Search node columns describe the incumbent search. Upper-bound states describe the separate exact proof.
- [differences.csv](differences.csv) and [differences_totals.csv](differences_totals.csv) give differences relative to the 0.25 tie-failure baseline, and strict-versus-weak differences at each margin.
- [frozen.csv](frozen.csv) and [frozen_totals.csv](frozen_totals.csv) track both original archived lists under all policies, including global eligibility, releases with any possible loss and the largest number of possible losses on one release.
- [graph_certificates.json.gz](graph_certificates.json.gz) stores the ordered direction labels per view, both selected lists, both edge unions with exact witnesses, and the releases with individually feasible claims and shared-weight pairs. Directions in the configuration records use zero-based indices into each view's claim array. The all-readers pairs per release are all two-element subsets of its individually feasible directions. Witness lead fractions have the order [original, surviving].
- [run.log](run.log) records all 96 verified configurations and 7,776 release-policy cases.

The equality between tie rules is specific to the four margins and release families audited here. The maximum sizes apply to separate lists optimized per view. The one-failure guarantee for such lists applies per view and release, under the indicated reader semantics.

