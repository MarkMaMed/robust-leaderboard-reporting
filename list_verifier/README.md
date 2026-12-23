# Independent audit of the no-anchor reporting policy

All 24 configurations matched the archive. The verification began with the released numerical rank columns, reproduced the 12 competition-rank tensors, then rebuilt the feasible directions and conflicts for all 1,944 one- or two-withdrawal releases. The audit tested 62,061 feasible-direction pairs across releases. It checked every archived edge witness and every excluded list and independently certified both optimal list sizes in every configuration.

| Weight domain | Eligible | Zero possible failures | Greedy | Maximum under common weights | Maximum across readers |
|---|---:|---:|---:|---:|---:|
| Near-equal | 958 | 742 | 875 | 875 | 800 |
| Simplex | 1,380 | 569 | 922 | 927 | 687 |

These numbers sum the 12 independently optimized views. Common weights means one shared weight vector per reader and release. Across readers allows each possible failed direction to use its own weight after the same release. Directions are conditional on endpoint survival and on their own original lead reaching one quarter of a rank. Both graphs count a surviving tie as failure.

## Reproduce

Use C++17 with GNU 128-bit integer support and Python with NumPy, pandas and SciPy. The audited versions were NumPy 2.2.6 and SciPy 1.18.1. These commands assume the project root is current and the optional original rank CSV files are under inputs/.

```sh
mkdir -p list_verifier/{tmp,cache}
export TMPDIR="$PWD/list_verifier/tmp"
export XDG_CACHE_HOME="$PWD/list_verifier/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
g++ -std=c++17 -O3 -Wall -Wextra list_verifier/boundaries.cpp -o list_verifier/boundaries
python3 -u list_verifier/verify.py --bundle . --inputs replay-full/inputs
```

Without the CSV rank inputs, omit the inputs argument to use the bundled comparison tensors. Omit the archive argument to test the live bundle results. Verification writes verified.csv and witness_misreading.json in the selected output directory. The production script also reproduced the archived CSV and JSON byte for byte.

## How the checks work

The independent enumerator intersects two halfspaces for each candidate direction and four halfspaces for each pair. It uses simplex vertices and active boundaries instead of clipping. A feasible closed slice of the simplex has a vertex. If that vertex has s positive coordinates, s−1 linearly independent tight failure inequalities hold on that support alongside normalization. The enumerator tests all such supports and active sets, obtains a candidate ray from signed minors, and checks all inequalities with signed integer arithmetic. A pair's four inequalities require supports of size at most five. Comparing both signs of a ray and testing the full inequalities preserves weak-boundary cases.

The verifier checks the optimality of each archived list by exhaustive include-or-exclude branching with clique-partition upper bounds and exact arithmetic. It checks list feasibility directly against all independently regenerated edges. An additional SciPy mixed-integer vertex-cover solve matches all 48 optima with HiGHS presolve disabled. With presolve enabled, the genetic_combo_100 simplex graph across readers returned 86 with a matching solver bound, even though its archived 87-direction feasible set passes every edge and the exact search rules out 88. Running with --milp-default-presolve reproduces the discrepancy in presolve_on.log.

The original archive stores shared-edge witnesses in simplex-generator coordinates. In the near domain the normalized criterion weight at position i equals 3/(4g) + w_i/(4 sum(w)). The file witness_misreading.json shows examples where directly normalizing near coefficients fails even the numeric inequalities. In the simplex domain the two coordinate systems coincide.

## Designated-list hardness

The cubic-graph reduction works under a one-withdrawal cap with three strict case orders under one criterion. For each designated direction, the sum of its three full gaps is one and its mean gap is one third. Deleting an incident edge model lowers that sum to zero exactly for the edge's two endpoint claims. Deleting a claim's dummy helps that claim. Deleting a claim endpoint makes that claim inapplicable. This realizes the cubic graph on the designated directions, and maximizing the reported list is Maximum Independent Set. The one-criterion formulation gives the same weights in all three domains. A cap of two may create extra conflicts through two different edge withdrawals, and a full eligible-list problem would also need to account for every eligible nondesignated direction.


The compiled boundary checks reject coefficients outside ±10⁷. A dot product has absolute value at most 5 × 4! × (10⁷)⁵ = 1.2 × 10³⁷, below 2¹²⁷ − 1. This guard also applies when assertions are disabled.
