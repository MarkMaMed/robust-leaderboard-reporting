# Shared-weight withdrawal stress test on BenchBench

The exact half-budget maximum simultaneous loss under up to two withdrawals was **6 on MMLU** (82 models) and **10 on BBH** (107 models). Direct lexicographic greedy achieved both values. Starting greedy from each possible single anchor also achieved the same values.

| Table | Models | Tasks per fold | Cap | Budget | Eligible directions | Active releases | Max I before retention | Max J before retention | Greedy J | Best single-start J | Exact optimum J |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MMLU | 82 | 15 / 14 / 14 / 14 | 1 | 41 | 4,051 | 81 / 82 | 56 | 6 | 2 | 2 | 2 |
| MMLU | 82 | 15 / 14 / 14 / 14 | 2 | 41 | 4,051 | 3,402 / 3,403 | 210 | 11 | 6 | 6 | 6 |
| BBH | 107 | 7 / 7 / 7 / 6 | 1 | 53 | 6,726 | 106 / 107 | 143 | 7 | 5 | 5 | 5 |
| BBH | 107 | 7 / 7 / 7 / 6 | 2 | 53 | 6,726 | 5,777 / 5,778 | 482 | 13 | 10 | 10 | 10 |

Cap 2 includes singleton releases. At cap 2, 1,530 eligible MMLU directions and 2,230 eligible BBH directions can fail in at least one release. An active release has at least one such direction. I counts directions that can fail under individually chosen weights in a fixed release. J uses one common weighting.

## Inputs and policy

Use the archived BenchBench MMLU and BBH task score tables already referenced by the paper. Keep the first row for each distinct model name and use every task score column. Preserve source column order and assign column index modulo four to one fold. A fold returns the mean of its per-task competition ranks, with higher scores preferred and ties sharing a rank. The same mixture of fold means applies before and after a withdrawal. The analysis allows the full probability simplex over the four fold weights, requires an original lead of at least one quarter of a mean rank unit and treats a surviving tie as a loss. Each budget is the integer floor of half the roster. The folds provide deterministic weighting groups for this scaling exercise. Results apply to these tables and this grouping. [BenchBench source paper](https://proceedings.mlr.press/v235/zhang24u.html)

At each step direct greedy selects the anchor that lexicographically minimizes the descending list of depths of still-possible releases, with ties decided by the sorted model name order. It compares exposure only among candidates at the same step, when the total number of possible releases is identical. Positive-depth histograms therefore suffice to represent the comparison. We evaluated greedy from the empty set and from every single anchor.

## Exactness and verification

The active release index clips the simplex at the original lead threshold for each eligible direction and tests the resulting vertices for harmful singleton and pair removals. An independent, reverse clipping enumeration clips by the surviving nonpositive lead and tests the original threshold. It matched every direction index for all 3,403 MMLU and 5,778 BBH releases.

For each active release, the depth executable intersects pairs of independent supporting planes with the simplex, including loss boundaries and simplex facets. It restricts a resulting line to the feasible region of any comparison supplying a selected boundary. Each comparison then contributes a closed interval or an empty intersection on that line. Sweeping the interval endpoints with entries before exits at ties gives exact depth along the line. The largest feasible intersection has a vertex whose active normals span the three-dimensional affine hull. Two independent active normals from that vertex therefore supply a line that includes it and preserves all the selected owners' conditions. Integer arithmetic and rational comparisons include boundary-only witnesses. All 9,179 returned weights and loss counts were replayed against freshly computed competition ranks from original scores for both rosters. In addition, the archive's polytope search reproduced 12 selected MMLU and two BBH release depths and individual losses.

For an upper bound, check that all releases disjoint from the selected half-budget anchors have depth at most the claimed value. For a lower bound, decrease that value by one and force every singleton whose depth exceeds the decreased value. Every remaining pair whose depth exceeds the decreased value must be covered. At cap 2, MMLU's threshold at five has two forced singletons and 741 residual edges. Disjoint cliques require 40 further anchors, for a total of at least 42. BBH's threshold at nine has 405 edges and no forced singletons. Disjoint cliques require at least 54 anchors. Each clique of size c forces c−1 anchors and can be checked directly against the pair edges. The cap-1 bounds each require 59 forced singletons at the threshold one below the optimum. These lower bounds and all upper policies were checked independently of the mixed-integer solver's status.

The verified MMLU worst release against the returned cap-2 policy deletes details_01-ai__Yi-34B-Chat and details_APMIC__caigun-lora-model-34B-v3 with fold weights proportional to (62282460, 5233025, 1351490, 4280843). The verified BBH worst release deletes Aquila2-7B and InternLM-Chat-7B-8K with weights proportional to (179151, 65128, 801703, 104742). The event files include every lost direction and its shared weights as integer numerators.

## Measured wall time

| Table | Workers | Active index | Exact release depths | Direct witness replay | Cap-2 policies and proof |
| --- | ---: | ---: | ---: | ---: | ---: |
| MMLU | 8 | 0.35 s | 1.41 s | 0.88 s | 0.58 s |
| BBH | 12 | 1.19 s | 16.52 s | 1.07 s | 1.57 s |

Measured on an AMD EPYC 9575F host with Python 3.12.3 and GCC 13.3.0. The Open LLM table's six tasks give much smaller folds and active releases with thousands of regions. The timed depth runs cover MMLU and BBH.

## Reproduction

Run from the project root on Linux with Python, NumPy, pandas, SciPy and a C++17 compiler supporting 128-bit integers. Keep the project copy of src/core.py on PYTHONPATH.

~~~sh
mkdir -p large_joint/tmp large_joint/cache
export TMPDIR="$PWD/large_joint/tmp"
export XDG_CACHE_HOME="$PWD/large_joint/cache"
export PYTHONPATH="$PWD/src:$PYTHONPATH"
g++ -O3 -std=c++17 large_joint/depth.cpp -o large_joint/depth
python3 large_joint/stress.py mmlu --workers 8
python3 large_joint/stress.py bbh --workers 12
python3 large_joint/check_index.py mmlu
python3 large_joint/check_index.py bbh
python3 large_joint/crosscheck.py
~~~

The table-specific cap2_summary.json files contain model names, task folds, anchor sets and proof trees. The cap2_depth.json files contain exact depths and witness weights for every nonzero release. File indices are zero-based into the corresponding model name list.

| Input | SHA-256 |
| --- | --- |
| inputs/bb/mmlu.tsv | e30a02ab2cb090c7fdd30c7dc7706a5ba0109dd0132f3b69d0230dc95cd477ca |
| inputs/bb/bbh.tsv | eeaf76d1265e5bd832cfe107381c83c4fbbcdf1d6690babdda1594b56708fd0a |
