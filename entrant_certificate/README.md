# Exact certificates for the shared and separate-position one-loss lists

The 24 certificate shards cover 12 benchmark views under full-simplex and near-equal weights. Each shard proves four exact maxima, combining entry only and entry with up to one withdrawal with shared and separate entrant positions. Both directions require an original lead of at least one quarter rank at the same weights and both endpoints must survive. Post-release ties count as losses. The separate-position rule allows a different entrant profile for each direction at the same weights and departure.

| Weight domain | Allowed changes | Shared positions | Separate positions |
| --- | --- | ---: | ---: |
| Full simplex | Entry only | 404 | 364 |
| Full simplex | Entry with up to one withdrawal | 365 | 333 |
| Near equal | Entry only | 616 | 591 |
| Near equal | Entry with up to one withdrawal | 580 | 561 |

These totals sum the per-view maxima. The files list every eligible direction and each selected list. The shared lists and edge witnesses come from the frozen records in the sibling entrant/ directory. The separate-position selected IDs were recovered by exact optimization of the archived relaxed graphs and match the reported list sizes.

## Verification

Run from this directory with NumPy installed, using the twelve original public performance CSVs. Obtain them through the bundle’s documented full replay, which pins the public sources.

```sh
python3 check.py --inputs /path/to/replay-full/inputs --output replay-certified-lists.csv
cmp summary.csv replay-certified-lists.csv
```

The 24 gzip files occupy about 2.51 MB and the full check took about six seconds. The verifier uses only integer and Boolean arithmetic, with standard Python and NumPy. It checks the selected directions and witness edges against the original rankings and does not load archived graphs, count tensors, a graph solver or an LP solver. Raw ranking tables are required for this end-to-end check. Aggregate pair counts alone do not retain the joint within-case entrant positions.

The checker performs two independent tasks.

1. It reconstructs the qualifying directions and verifies feasibility of each selected list. It enumerates each pair in the list and all allowed roster changes with surviving endpoints. Exact simplex checks at the axes and qualification threshold boundaries eliminate 505,103 contexts because at least one direction cannot lose. For the other 27,515 contexts it verifies a stored nonnegative integer combination of the necessary weight inequalities. The combination is strictly negative on every generating axis. In the shared case the inequalities include the minimum sum of the two changes using one legal cut in each cell. The check covers 93,925 selected pair occurrences and 532,618 pair–roster contexts.
2. It rules out every independent set one larger than the selected list using a trace on a subset of witnessed conflict edges. Each edge is checked directly at its saved integer weights. Shared entrant sums are checked by recovering the cell minima and counting the cells that can shift one rank of loss from one direction to the other. Isolated and degree-one vertices give exact reductions for independent-set size. The trace either counts remaining vertices, partitions them into cliques, or verifies both alternatives for a branch vertex. The upper proofs have 8,344 nodes. The lower and upper bounds establish all 96 maxima without relying on completeness of the archived conflict graphs.

A shard stores the view and weight-domain IDs, sorted incumbent names, ordered pairs of endpoint indices, supporting witnesses, and four list records. In a list record, selected direction IDs index the stored directions, edge references index the witness pool, and exclusion records identify a pair and withdrawal followed by its integer multipliers. An edge witness stores two direction IDs, the withdrawal index, homogeneous criterion weights, and optional sums for the shared entrant. A withdrawal index of minus one represents no withdrawal. The trace’s root is the last node, so all referenced children precede their parents.

## Optional regeneration

The frozen certificates can be replayed independently of their generation. To build fresh copies from this archive using the same public CSVs, run the following command. This optional step uses SciPy to propose multipliers, verifies each proposal with integer arithmetic, and reads the bundled graphs and its relaxed-only witnesses. The machine checker does not depend on how the proposed multipliers were obtained.

```sh
python3 build.py --bundle .. --inputs /path/to/replay-full/inputs --output new-certificates
python3 check.py --inputs /path/to/replay-full/inputs --proofs new-certificates
```
