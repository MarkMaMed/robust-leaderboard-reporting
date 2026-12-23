# Withdrawal audit of the published scFoundry ranking

The published weights preserve all 179 directions whose original lead is at least a quarter of a mean rank when up to two other methods withdraw. Equal family weights preserve all 183 of their qualifying directions. Along the segment between equal and published weights, one of 193 directions can fail, so the entire list of 193 satisfies a limit of one loss at any one withdrawal and weighting.

The benchmark contains 20 methods and 26 fixed tissues. Every scored metric has all 20 values on tissues where that metric is present. The three biological metric families are observed on all tissues. The batch family is observed on 19. Each tissue averages within the available families and renormalizes the family weights over those available. This audit uses the published averaged-tie rule, higher raw scores as better, and excludes iLISI from aggregation. Every method can withdraw. A claim is evaluated only while its two endpoints survive. [Published ranking](https://svvord.github.io/scFoundry-docs/results/index.html#the-ranking) · [Published scoring protocol](https://svvord.github.io/scFoundry-docs/reproducing/metrics.html#ranking-across-tissues)

## Quarter-rank policy

| Family weights | Eligible | U | I | J | Safe individually | Largest list with at most one loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Published, fixed | 179 | 0 | 0 | 0 | 179 | 179 |
| Equal, fixed | 183 | 0 | 0 | 0 | 183 | 183 |
| Equal-to-published segment | 193 | 1 | 1 | 1 | 192 | 193 |

Each count allows up to two withdrawals. Eligibility requires an original lead of at least 1/4 at some allowed weight and failure counts a surviving lead at or below zero at the same weight. U counts distinct directions with a witness. I maximizes the count for one common withdrawal, allowing different weights across directions. J maximizes the count for one common withdrawal and one common weight. At a fixed weight I and J agree by construction. All 20 single withdrawals give U = I = J = 0 in each of the three policies at this margin.

The fixed published weights are (13/40, 1/10, 13/40, 1/4) in the order cluster-label concordance, continuous cell-type separation, local cell-type neighborhood structure, and batch mixing. Equal weights are (1/4, 1/4, 1/4, 1/4). In the segment calculation the weight is (1 - t) times the equal vector plus t times the published vector for 0 <= t <= 1. The batch weight is always 1/4, so renormalizing the other three families on seven tissues divides by the constant 3/4. Aggregate rank gaps are therefore affine in t.

The segment witness withdraws SCimilarity and scGPT (integrated). At t = 8630/24519 the original lead of scVI (de novo) over CellPLM is exactly 1/4 and the surviving lead is -46417/6374940, about -0.00728. This gives a strict reversal. The largest original leads that can be erased over all directions and up to two withdrawals are 16603/93600 (0.1774) at the published weights, 395/1872 (0.2110) at equal weights, and 20686/80301 (0.2576) on the segment. The latter reaches a surviving tie.

## Rank-range sensitivity

Range fractions divide the original rank gap by the full available rank range of 19 across the 20 methods. At 1/76 of that range the qualifying condition is exactly the quarter-rank policy. Dividing a surviving gap by the available survivor rank range preserves its sign. The rows below allow up to two withdrawals.

| Fraction of full range | Mean-rank threshold | Fixed published (eligible, U/I/J, list) | Fixed equal (eligible, U/I/J, list) | Segment (eligible, U/I/J, list) |
| --- | ---: | --- | --- | --- |
| 0.25% | 0.0475 | 189, 4/2/2, 188 | 190, 6/3/3, 187 | 201, 29/12/4, 186 |
| 0.5% | 0.095 | 187, 2/1/1, 187 | 188, 4/2/2, 187 | 200, 27/9/3, 192 |
| 1% | 0.19 | 182, 0/0/0, 182 | 185, 2/1/1, 185 | 196, 8/3/1, 196 |
| 1/76 | 0.25 | 179, 0/0/0, 179 | 183, 0/0/0, 183 | 193, 1/1/1, 193 |
| 2% | 0.38 | 177, 0/0/0, 177 | 177, 0/0/0, 177 | 187, 0/0/0, 187 |
| 5% | 0.95 | 156, 0/0/0, 156 | 159, 0/0/0, 159 | 167, 0/0/0, 167 |
| 25% | 4.75 | 71, 0/0/0, 71 | 73, 0/0/0, 73 | 76, 0/0/0, 76 |

At 0.25% under the published weights, removing CellFM and scGPT reverses both Geneformer over scPRINT (1603/18720 to -203/6240) and Seurat CCA over PCA (4711/93600 to -409/93600). The conflict graph has one edge, and it costs exactly one direction to attain the one-loss limit. At the same threshold the segment graph has 49 edges. It admits 14 of 29 individually vulnerable directions together with all 172 safe directions.

## Reproduction

Use Python 3.10 or newer and its standard library. Use the fixed public downloads and the recorded public ranking HTML. Expected SHA-256 values are in the script and the JSON. The HTML check compares all 20 computed values directly against the displayed two-decimal ranks, allowing for method labels annotated on the page.

- [Biological metric scores](https://svvord.github.io/scFoundry-docs/_downloads/6b3419ee6dccb9743f24ca52cc9df872/benchmark-tsv2-bio.csv) as scfoundry_bio_scores.csv
- [Batch metric scores](https://svvord.github.io/scFoundry-docs/_downloads/6e23eaaf75a81ff26bd34106d6d25113/benchmark-tsv2-batch.csv) as scfoundry_batch_scores.csv
- [Published results HTML](https://svvord.github.io/scFoundry-docs/results/index.html) as scfoundry_results.html

From the parent directory, run

    python3 -B weighted/audit_scfoundry_withdrawals.py \
      --input-dir scfoundry-inputs --output weighted/results.json \
      > weighted/summary.tsv

The run reranks 291 tissue-by-metric panels, 82 with ties, across the original roster, all 20 single withdrawals and all 190 double withdrawals. It checks 1,111,620 doubled midranks against an independent score-comparison contribution calculation and verifies 422 aggregate rank-sum invariants. All arithmetic for claims is integer or rational. A failure region intersects the allowed t interval with two closed linear inequalities. The program finds J by a closed-endpoint sweep and independently checks it by counting failures at every interval start. It creates a conflict edge only when both intervals in one withdrawal share a t. The maximum independent set includes all isolated directions. A component-wise include/exclude search gives an exact optimum, independently checked by excluding a vertex cover one smaller. The JSON includes raw-input hashes, reproduced published ranks, exact witnesses, the conflict edges, the selected directions, and all scenario failure intervals at the quarter-rank threshold.

This is a counterfactual audit of a fixed public embedding and integration ranking. The segment and range fractions are sensitivity choices. The results quantify the preservation of ordinal claims on the published scores.
