# Shared incumbent templates

A hypothetical entrant ties one surviving incumbent in every case and criterion. An eligible direction requires a quarter-rank original lead at the common weights. A nonpositive post-release lead counts as a loss if both endpoints survive. Shared-template releases choose one template for every direction in the view. The separate-template comparator may choose a different template for each direction at the same departure and weights. Entry is capped at one. The joint policy also allows up to one withdrawal, excluding the template from the departing slot. These are ordinal stress scenarios. They provide no model of the scores or frequency of future entrants.

If a template enters, each incumbent gains one worse competition rank in the cells where it strictly follows that template. The archived count tensor therefore gives the exact rank-sum changes for every template. For a direction comparing A over B, tying the second endpoint B gives the smallest possible lead in every criterion simultaneously. This placement minimizes the lead in every cell, including cells in which A ties or beats B. Since B survives whenever the direction can fail, the separate-template comparator coincides with the separate-position relaxation.

| Weight domain | Policy | Shared-template maximum | Separate-template maximum | Shared edges | Separate edges |
| --- | --- | ---: | ---: | ---: | ---: |
| Full simplex | Entry only | 693 | 364 | 3,165 | 37,862 |
| Full simplex | Entry plus withdrawal | 520 | 333 | 15,271 | 41,088 |
| Near equal | Entry only | 775 | 591 | 403 | 4,894 |
| Near equal | Entry plus withdrawal | 694 | 561 | 1,351 | 5,896 |

Each row sums exact per-view optima across the twelve primary views. The shared policy yields a larger maximum in 47 of 48 comparisons. The exception is the chemical combination top-5000 full-simplex joint policy, where both maxima are 15. The graph with freely placed shared entrants contains the shared-template graph on every view. The latter gives a larger maximum in 46 of 48 comparisons, with ties on the chemical combination top-5000 joint policy under both weight domains.

## Replay

The ordinary replay uses the archived count tensors and metadata in results/. Run from the artifact root with a GNU C++17 compiler and the Python packages in requirements.txt.

```sh
mkdir -p replay-templates
g++ -O3 -std=c++17 templates/independent.cpp -o replay-templates/independent
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 templates/run.py \
  --solver replay-templates/independent --output replay-templates --check-unrestricted
cmp templates/views.csv replay-templates/views.csv
cmp templates/totals.csv replay-templates/totals.csv
```

The optional cross-check compares all separate-template edges against the archived separate-position graphs, verifies shared-template edge containment in the freely placed graph, and compares the separate-template sizes with the archived exact bounds. The full replay took about 10 seconds after compiling. Run the optional raw-rank verification after obtaining the original public performance CSVs through the documented full artifact replay.

```sh
python3 templates/check_raw.py --inputs replay-full/inputs
```

The raw verification recomputes all count tensors and directly reranks the original methods together with each copied template after every allowed departure, covering 1,956 roster and template choices in the twelve views. A separate check exhaustively enumerated independent sets for 351 synthetic graphs and checked the bounds from early interruption.

The per-view compressed JSON reproduces every conflict with two direction indices, the withdrawal index, both template indices and one integer criterion weight vector. Divide the vector by its sum. A withdrawal or template index of minus one represents its absence. The two template indices agree under the shared policy. In each graph the C++ solver checks the independent-set upper bound by exhaustive branching with clique partitions and integer vertex reductions. The report gives the selected list size and an upper bound on the optimum. All bounds closed at the default node limit.

After compilation, run python3 templates/check_solver.py from the artifact root to check the 351 small graphs.
