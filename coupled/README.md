# Shared anchors and withdrawals across paired views

The comparison uses the five top-100/top-5000 pairs with identical method identifiers. Cellular IID is excluded because the top-100 roster contains `controlMean` where the top-5000 roster contains `baseControl`. Each pair keeps one shared set of floor(m/2) anchors and allows up to two common withdrawals outside it. The original lead threshold is 1/4.

For each common withdrawal, J sums the two views' simultaneous losses, with one weight vector per view. The weight vectors are independently optimized and have six and four dimensions. I allows a separate weight vector for each direction and still uses one common withdrawal. U counts view-labelled directions with an individual witness in any admissible withdrawal. Thus, at a fixed anchor set, U adds the two per-view unions. Enforcing a common withdrawal changes J and I because their sums are taken before maximizing over withdrawals.

| Weight family | Anchors and withdrawal policy | J | I | U |
| --- | --- | ---: | ---: | ---: |
| rho = 1 | No anchors, common withdrawal | 51 | 168 | 594 |
| rho = 1 | No anchors, separate withdrawals | 57 | 182 | 594 |
| rho = 1 | Separate half-budget anchors and withdrawals | 25 | 90 | 248 |
| rho = 1 | Shared half-budget anchors, separate withdrawals | 32 | 105 | 272 |
| rho = 1 | Shared half-budget anchors and withdrawal | 30 | 92 | 272 |
| rho = .25 | No anchors, common withdrawal | 24 | 69 | 173 |
| rho = .25 | No anchors, separate withdrawals | 29 | 83 | 173 |
| rho = .25 | Separate half-budget anchors and withdrawals | 7 | 11 | 19 |
| rho = .25 | Shared half-budget anchors, separate withdrawals | 7 | 13 | 26 |
| rho = .25 | Shared half-budget anchors and withdrawal | 7 | 12 | 26 |

Each optimized cell is minimized for its own objective. Counts sum over settings. Under all mixtures, imposing a shared anchor set raises the independent J total from 25 to 32 when each view may choose its own withdrawal. Coupling the withdrawals lowers it to 30. With near-equal weights, each of the five settings attains its independent J bound with one shared anchor set.

| Pair | Full simplex unanchored J | Full simplex shared J | Full simplex separate J | Near-equal unanchored J | Near-equal shared J | Near-equal separate J |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cellular OOD | 11 | 5 | 5 | 4 | 2 | 2 |
| Chemical combination | 4 | 3 | 3 | 1 | 0 | 0 |
| Chemical single | 9 | 6 | 5 | 5 | 3 | 3 |
| Genetic combination | 12 | 8 | 7 | 6 | 2 | 2 |
| Genetic single | 15 | 8 | 5 | 8 | 0 | 0 |

Among U-optimal shared sets, J totals 35 under all mixtures and 10 near equal weights. Optimizing J instead reduces these to 30 and 7, at a minimum cost of 29 and 3 lost certificates. Best attainable U among J-optimal sets is 301 and 29. Among I-optimal sets, J ranges from 33 to 35 under all mixtures and is 7 near equal weights. Best attainable I among J-optimal sets is 97 and 12.

Genetic single contributes three of the five additional joint losses from pooling anchors under all mixtures. Its U-optimal set gives U = 52 and J = 11. The worst common withdrawal removes baseControl and linearModel, producing two losses on top-100 and nine on top-5000. The J optimum gives J = 8 and can achieve U = 56. With that anchor set, removing AttentionPert and GEARS produces seven losses on top-100 and one on top-5000. Guaranteeing J at most seven requires at least eight anchors, exceeding the seven-anchor budget.

## Reproduction

Run the scripts from the project directory with `source env.sh` and point `TMPDIR` and `XDG_CACHE_HOME` into this directory. `run.py` enumerates all half-budget sets from the per-view joint archive. It outputs `pairs.csv`, `pairs.json` and `totals.csv`. The JSON also gives the objective ranges among optimal anchor sets and the first maximum releases. Where an example set is shown, ties are resolved by the smallest other objective values in U, J, I order, then the smallest mask.

`verify.py` directly reranks all 1,524 single-view scenarios in the paired analysis. It checks every archived individual failure list against exact clipped-simplex tests and checks the reported integer weight witness for each joint count. The archived branch-and-bound search supplies the per-deletion J upper bounds. A separate forced-vertex and vertex-cover calculation verifies the half-budget J and I thresholds. `verified.json` gives the thresholds with minimum anchor sets and the exact leads for selected example releases.

