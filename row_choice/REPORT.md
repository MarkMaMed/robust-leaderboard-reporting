# MMLU row-choice sensitivity

The archived BenchBench MMLU table contains 98 rows and 82 distinct literal `model_name` values. Fourteen names occur twice and one occurs three times, accounting for 16 extra rows. Twelve repeated names have different 57-task vectors. Three repeat the same vector with different `split_name` values. All names carry the `details_` prefix. The first four columns are the unnamed row index, `model_name`, `split_name` and `average_score`. The solver uses the subsequent 57 task columns in source order and uses the model name as the roster identifier. All 98 split labels are distinct. The table is sorted by descending `average_score`, which matches the unweighted task mean within floating-point precision. First and last mean the higher and lower displayed aggregate within a conflicting name, respectively. File order does not consistently follow split timestamp order.

First and last retain the same 82 names. Switching rows changes 426 task values across the 12 conflicting names and changes 4,926 pair-by-task orderings, counting a tie as its own relation. Drop conflicts retains 70 names whose scores agree under either row choice. All scenarios use the same four task folds, of sizes 15, 14, 14 and 14, the full shared weight simplex, a minimum original lead of one quarter of a rank unit, and cap two inclusive of single withdrawals. The second result for the 70-name roster uses that roster's half-budget.

| Row rule | Names | Budget | Eligible directions | Active releases | Unanchored J | Direct greedy J | Best single-start J | Exact optimum J |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | 82 | 41 | 4,051 | 3,402 / 3,403 | 11 | 6 | 6 | 6 |
| Last | 82 | 41 | 4,031 | 3,402 / 3,403 | 12 | 6 | 6 | 6 |
| Drop conflicts | 70 | 41 | 2,924 | 2,481 / 2,485 | 10 | 6 | 5 | 5 |
| Drop conflicts | 70 | 35 | 2,924 | 2,481 / 2,485 | 10 | 6 | 6 | 6 |

A fixed 41-anchor budget on 70 names retains 58.6% of that roster. Removal excludes 918 release sets, including 12 singleton and 906 pair releases, and reranking can also change the depths on releases still in scope. Changing from first to last keeps all release sets and changes the depth of 1,755 of 3,403. Depth increases in 744 releases and decreases in 1,011.

| Fixed 41-anchor policy | Evaluated on first | Evaluated on last |
| --- | ---: | ---: |
| Certified first policy, identical to the archived first policy | 6 | 10 |
| Certified last policy | 9 | 6 |
| First direct greedy | 6 | 8 |
| Last direct greedy | 9 | 6 |

The two certified anchor sets share 31 of 41 names. On the last-row matrix, the first-row policy's worst release removes `details_Brillibits__Instruct_Mixtral-8x7B-v0.1_Dolly15K` and `details_mistralai__Mixtral-8x7B-v0.1` and loses 10 directions at weights proportional to `(20554635, 125713035, 474047, 69132735)`. On the first-row matrix, the last-row policy loses 9 directions when `details_Mihaiii__Pallas-0.5-LASER-0.2` and `details_Mihaiii__Pallas-0.5-LASER-exp2-0.1` are withdrawn at weights `(0, 0, 0, 1)`. The transfer results apply to these exact anchor sets.

All 9,285 active releases' weights and lost directions replay against ranks computed directly from the original scores with the chosen rows. Independent reverse clipping confirms each active direction over all 9,291 candidate releases across the three rosters. The reproduced first-row release depths, directions and integer witnesses match the archive in full. Each upper bound follows from checking all releases disjoint from its anchor policy. The lower bound for each row of the results table is verified by forced singletons and disjoint cliques at the threshold one below the optimum. Those certificates require at least 42, 43, 43 and 36 anchors, respectively.

## Reproduction

From the project root, use Python with NumPy, pandas and SciPy and a C++17 compiler supporting 128-bit integers. The script copies `large_joint/stress.py`, `large_joint/depth.cpp` and `src/core.py` into its output and compiles the exact depth solver there. It also reads the bundled first-row depth and policy as references. Pass `--input`, `--bundle` and `--out` when using other paths.

~~~sh
python3 row_choice/row_choice.py --workers 8
(cd row_choice && sha256sum -c REFERENCE.sha256)
~~~

`summary.json` includes the model and task identities, conflicting-name diagnostics, anchor sets, worst releases, transfer scores and vertex-cover certificates. Each depth file records every active release with its exact depth, weight witness and lost directions. In the depth files and cover certificates, model indices are zero-based into the corresponding roster's name array. Source TSV SHA-256 is `e30a02ab2cb090c7fdd30c7dc7706a5ba0109dd0132f3b69d0230dc95cd477ca`.
