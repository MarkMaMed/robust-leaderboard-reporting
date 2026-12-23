# Equal-weight coverage and selection among longest reports

A report is an independent set of directed comparisons in a training conflict graph. The graphs use the full weight simplex, a failure budget of one, and one template-constrained entrant with no exit. The fixed policy copies one incumbent's placements throughout. The one-dataset exception policy also allows copying another incumbent on one complete dataset. In a per-reader conflict, the two directions fail at the same weight vector. In an across-reader conflict, they may fail at different weights under the same entry.

The secondary objective evaluates one reader that weights all criteria equally. A direction initially qualifies at an average rank lead of at least one quarter. A lead of zero or lower after entry counts as a loss. Coverage is the minimum surviving count over the entry templates. For any independent report, a release can erase at most one initially qualified equal-weight direction. Otherwise that release at equal weights would witness an edge between two selected directions. Thus the minimum surviving count equals the number of initially qualified directions minus one if some selected direction can be erased. This criterion is used with both conflict rules.

## Held-out rosters

The exploratory analysis uses 142 leave-one-model-out rosters, each with a frozen case panel. The two across-reader training graphs are formed from the reduced roster. The observed ranks of the removed model are restored to evaluate the selected reports. The length-only family consists of all longest reports. The equal-weight family first maximizes length and then maximizes worst-case equal-weight coverage. Uniform selection is calculated separately within each family on each roster.

| Entry policy | Rosters with some violating optimum, length only → equal weight | Rosters with every optimum violating | Expected number of violating rosters, length only → equal weight |
| --- | ---: | ---: | ---: |
| Fixed | 24 → 18 | 0 → 0 | 4.035676 → 4.080207 |
| One-dataset exception | 6 → 4 | 0 → 0 | 0.777102 → 1.305662 |

The expectation is the sum of 142 exact fractions. Each numerator counts optima containing an observed conflicting pair, and each denominator counts all optima of the corresponding objective. These fractions describe list selection for the recorded restorations. The analysis assumes only the stated distribution over lists at each roster.

- `PLAN.md` records the scope of the exploratory follow-up.
- `selection.py` counts secondary optima and exposed lists in `secondary.csv`. It checks the objective identity exhaustively over 5,184 labeled four-vertex cases.
- `independent/equal_weight.py` starts from the pinned rank CSVs, derives equal-weight qualification and vulnerability masks with a separate implementation, and reconstructs all observed edge sets. It verifies the original length-only triples and recounts the two families. The output is `independent/trials.csv` and `independent/summary.csv`. Its own exhaustive subset enumeration checks 280 small generated cases.

## Twelve full ranking tables

Both objectives optimize worst-case equal-weight coverage. The free objective permits reports of any size. The length-constrained objective permits only longest reports under the same training graph. Each total sums separately optimized tables. There are 750 initially qualifying directions at equal weights across the 12 tables.

| Conflict rule | Entry policy | Total longest length | Free coverage | Coverage at longest length |
| --- | --- | ---: | ---: | ---: |
| Per reader | Fixed | 693 | 436 | 428 |
| Per reader | One-dataset exception | 639 | 404 | 388 |
| Across readers | Fixed | 345 | 309 | 309 |
| Across readers | One-dataset exception | 342 | 292 | 288 |

- `coverage_counts.py` independently searches the four combinations of rule and policy across the 12 tables and writes `coverage_counts.csv`. Its `common` label denotes a per-reader conflict.
- `full/coverage.py` checks the archived full-table results in `full/views.csv`, `full/totals.csv` and `full/certificates.json`. It reranks the pinned raw tables, validates the per-reader edge witnesses, and reconstructs the across-reader edges from scratch. It checks every returned report against every allowed template before proving optimality by integer clique partitions and branching. A higher coverage score would require one more qualified direction while avoiding erasable directions, or at least two more qualified directions when any direction can be erased. The certificate records witnesses and search-node counts for both upper-bound branches. Indices refer to the associated `blocks/output` table in the artifact. The replay uses saved candidates with `--verify`. Regenerating candidates uses SciPy's mixed-integer optimizer.
- `compare.py` checks all 284 held-out and 48 full-table rows against their separate implementations. Run `python3 -B selection/compare.py` to check the archived outputs using only the Python standard library.

## Exact counterexamples

`toy/REPORT.md` describes the boards and held-out placements. The smallest three-incumbent example raises the uniform violation fraction from 1/4 to 1 with two metrics and two cases. The verifier exhausts all 576 three-incumbent, one-case board-release pairs and certifies the two minimal dimensions among boards with at least three incumbents. A separate example isolates the loss deduction and raises the fraction from 2/4 to 2/2. `toy/verify.py` regenerates `toy/certificate.json` by direct reranking and rational interval arithmetic. It uses only the Python standard library.

## Offline replay

Run from the artifact root using Bash, Python 3.12, NumPy, pandas and SciPy. Use the pinned versions in the root `requirements.txt`. The twelve performance CSVs must already be available under `replay-full/inputs`, or provide their directory. Their checksums are in `sources.json`. Generate the across-reader graphs using the existing artifact entry point if needed. This local step needs a C++17 compiler and writes to the graph output directory.

```bash
python3 -B reader_templates/correlated.py --bundle . \
  --inputs replay-full/inputs --output replay-correlated --workers 4
cmp reader_templates/all.csv replay-correlated/all.csv
cmp reader_templates/held.csv replay-correlated/held.csv
```

With those inputs and graphs in place, run the selection replay. It verifies the toy and held-out outputs against the archived files, repeats the search across all 12 full tables, and proves the saved full-table candidates optimal. Use a new work directory. All outputs go there, and the original artifacts remain available as verification references.

```bash
bash selection/replay.sh
# Optional arguments give existing inputs, existing graphs, new work, and worker count.
bash selection/replay.sh replay-full/inputs replay-correlated replay-selection-check 4
```

The top-level artifact README describes how to obtain the checksum-pinned raw tables when they are unavailable locally. See `../reader_templates/README.md` for existing graph construction and independent validation. For a self-contained toy replay from the artifact root, run the following commands.

```bash
python3 -B selection/toy/verify.py --output toy-certificate-replay.json
cmp selection/toy/certificate.json toy-certificate-replay.json
```
