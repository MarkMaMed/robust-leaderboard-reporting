# Single-case census

We tested the same question at two reporting scales. Pooled analyses use one list for an entire view. This directory asks what happens if a curator publishes a separate list for every case. Weights vary within the selected domain. All directions in a list face the same entrant, at most one loss is allowed, and a tie counts as a loss. No withdrawal is permitted here. The margin is one quarter of a rank. Results describe existing orders. Repeated cases in different views are dependent.

The diagnostic in slices/ fixed the first complete case in every dataset and view before running the tests. The present census followed this diagnostic and includes all of its rows. The sorted dataset and operation keys identify the reporting units. None of the 8,670 case occurrences was chosen by its result.

| Weight space | Reports | Exact list total | Fractional list total | Lists shortened | Additional edges |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full simplex | 8,670 | 419,256 | 413,109 | 4,631 | 1,844,452 |
| Near equal | 8,670 | 564,220 | 561,499 | 2,366 | 124,481 |

An integral placement chooses a single cut of each criterion order. A shared fractional placement may mix the two incomparable minima within a criterion. This can only add conflicts and shorten the list. The pooled primary tables had no fractional-only edge. At case level, the fractional relaxation reduces the total number of selected directions by 1.47% and 0.48% respectively. All bounds closed.

## Reproduction

From the root of a scratch copy after full replay, run the following commands with a GNU C++17 compiler. Choose the number of processes with --workers. Default 2. A 24-process replay took approximately two minutes on the development server.

    mkdir -p replay-census
    g++ -O3 -std=c++17 templates/independent.cpp -o replay-census/independent
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 census/run.py --inputs replay-full/inputs --solver replay-census/independent --output replay-census --workers 2
    cmp census/views.csv replay-census/views.csv
    cmp census/totals.csv replay-census/totals.csv
    python3 census/check.py --replay replay-census

The comparison script checks all numeric columns, includes every zero and matches the 164 corresponding sample rows. Compare indices after decompression to allow gzip implementation differences. Each element of indices.json.gz gives two lists, exact then relaxed. Their zero-based indices refer to the eligible ordered pairs in lexicographic order of the sorted method names for the corresponding row of views.csv. The selected_pair_tests column counts all unordered pairs of eligible directions before the single-loss test. A live selection with only one claim has no pairwise constraint.

The count tensors used for withdrawals alone are insufficient for a general shared entrant. These checks use released rank columns, preserve ties, rerank after exclusions and exhaust the relevant joint cuts. The ledger and worked examples in slices/ are a second check on the 82 diagnostic cases.
