# Entry with one dataset-specific template

The entrant ties an incumbent in each metric and case. It uses one default incumbent across the view and can switch to a second incumbent for every case of one value of `DataSet`. Both template indices and the possible exception are enumerated. The setting is entry only, with original lead at least 1/4, post-entry lead at most zero, and a common full-simplex criterion weighting. All cases carry equal weight. The guarantee is at most one loss per view, entrant profile and weighting.

There are 1,380 eligible directions over the twelve cleaned primary scPerturBench views, with 8,670 pooled case slots and 82 dataset-by-view blocks. The graph with one exception has 6,188 edges and its maximum independent-set lengths sum to **639**. The corresponding single-template, unrestricted shared-entry and separate-position results are 3,165/693, 33,355/404 and 37,862/364. Each graph in that order contains the previous graph in every view. The independent-set upper and lower bounds agree for all 48 graphs.

| View | Single-template maximum | One-exception maximum | Unrestricted shared maximum | Separate-position maximum |
| --- | ---: | ---: | ---: | ---: |
| Cellular IID top-100 | 86 | 80 | 45 | 38 |
| Cellular IID top-5000 | 82 | 77 | 48 | 43 |
| Cellular OOD top-100 | 65 | 60 | 33 | 27 |
| Cellular OOD top-5000 | 75 | 72 | 47 | 43 |
| Chemical combination top-100 | 15 | 15 | 11 | 9 |
| Chemical combination top-5000 | 17 | 17 | 15 | 15 |
| Chemical single top-100 | 28 | 26 | 17 | 14 |
| Chemical single top-5000 | 38 | 34 | 26 | 25 |
| Genetic combination top-100 | 71 | 64 | 33 | 29 |
| Genetic combination top-5000 | 73 | 63 | 44 | 41 |
| Genetic single top-100 | 63 | 56 | 30 | 29 |
| Genetic single top-5000 | 80 | 75 | 55 | 51 |
| **Sum** | **693** | **639** | **404** | **364** |

The exception creates 3,023 conflicts beyond the single-template graph. Ten views have shorter optimal lists, with a total reduction of 54. Both chemical combination views have one dataset value, so every exception profile is equivalent to a constant profile and their graphs and maxima coincide. Among the archived single-template lists, 273 pairs are new conflicts. The selected one-exception lists retain 570 positions from those particular lists, drop 123 and add 69. Other optima can have different overlaps.

## Witness

For cellular IID top-100, tie baseMLP except on KaggleCrossPatient, where the entrant ties baseReg in 30 of 217 cases. Weight PCC and Wasserstein distance in ratio 1:32 and set the other weights to zero. The following comparison pair was independently checked against every constant template and every simplex weighting. Both directions occur in the archived single-template optimal list, and a dataset-exception witness makes them simultaneously fail.

| Direction | Original PCC and Wasserstein gap sums | New PCC and Wasserstein gap sums | Original lead | New lead |
| --- | ---: | ---: | ---: | ---: |
| SCREEN over baseMLP | (540, 56) | (517, -38) | 212/651 | -233/2387 |
| scPreGAN over baseReg | (1460, 11) | (1560, -49) | 604/2387 | -8/7161 |

## Replay and files

Pass the existing paper artifact root, the directory containing the twelve original `*_performance_top*.csv` files from the archived scPerturBench revision, and an optional output directory. See the artifact root README and `sources.json` for raw data provenance. Replay uses Python 3.10 or newer, NumPy, and GNU C++17. The script runs with one CPU thread and stores the binaries, cache, temporary files and all outputs in the output directory.

```sh
bash replay.sh /path/to/artifact /path/to/raw-inputs ./replayed
cmp output/views.csv replayed/views.csv
cmp output/totals.csv replayed/totals.csv
cmp output/independent_bounds.csv replayed/independent_bounds.csv
```

- `run.py` reads the archived weak orders by (`DataSet`, `op`), keeps only complete original cases, removes CPA in genetic views, and verifies the complete raw count tensor against `results/`. The entrant increments an incumbent's competition rank exactly where it has strictly better order. For each view with `m` incumbents and `d` dataset values, it evaluates `m + d*m*(m-1)` labeled profiles. A label includes the default and exception templates and the exception dataset. Multiple labels can give identical rank effects. In all, 14,102 labeled profiles are considered.
- `graph.cpp` finds the two-direction intersections exactly. It clips the simplex by the two original qualification forms, prunes single-direction impossibility and tests common feasible pure-criterion axes. It then intersects the two new losses on the old feasible polytope, testing old vertices and crossing chords with integer arithmetic. The verifier constructs the old feasible vertices independently from supports of size up to three and tests the two losses via a ratio condition on vertices in opposite sign quadrants. It directly reranks the raw weak orders with the added tied row and checks all candidate comparison pairs, including pairs outside the prior unrestricted graph. It also recomputes the entire single-template graph. Tight qualifications and losses count.
- `check_bounds.py` and `bound.cpp` verify archived or newly selected sets and reproduce the exact upper bounds via complement-clique search with integer greedy-coloring bounds. The primary independent-set solve uses `templates/independent.cpp` from the base artifact.
- The per-view compressed JSON includes direction indices into `pairs`, lists of model names and criteria, dataset case counts, enumerated `profiles`, a witness for every feasible pair, the selected exception list, and the selected fixed, unrestricted, and separate baseline lists in that order. Each profile has three indices for the default model, alternate model and exception dataset. The dataset index uses the JSON dataset iteration order, which is lexicographic. A value of minus one denotes a constant profile. Each witness gives two direction indices, a profile index, then integer weights. Divide the weights by their sum. `views.csv` and `totals.csv` summarize results. `examples.json` gives concrete additional conflicts. `independent_bounds.csv` records all checked optimization bounds.

## Scope

The experiment restricts one shared entrant's ordinal placements to a finite family. It imposes one split by the recorded dataset label and keeps the template fixed across metrics and cases within each side of the split. The sums are over separate view-level optimizations. The analysis is exploratory and gives worst-case guarantees for the indicated roster, case selection, ranking rules, weights and profile family. It gives no probability for a new entry or empirical estimate of benchmark performance, and it covers neither withdrawals nor data-dependent switches at the case or criterion level.

