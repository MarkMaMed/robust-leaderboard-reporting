# Per-reader one-loss lists under a reversal threshold of 0.05

This exact fractional calculation gives an aggregate lower bound of 381 selected directions over twelve scPerturBench ranking tables. Each table uses the full weight simplex and one unrestricted entrant, with zero or one incumbent departure. A direction qualifies at an original mean rank lead of at least \(1/4\). It counts as lost if its updated mean lead is at most \(-1/20\) and both endpoints survive. Each reported list permits at most one loss at any common reader weighting and shared update.

| View | Eligible directions | Selected directions |
| --- | ---: | ---: |
| Cellular IID top 100 | 152 | 42 |
| Cellular IID top 5000 | 150 | 45 |
| Cellular OOD top 100 | 171 | 29 |
| Cellular OOD top 5000 | 150 | 44 |
| Chemical combination top 100 | 26 | 10 |
| Chemical combination top 5000 | 22 | 15 |
| Chemical single top 100 | 64 | 16 |
| Chemical single top 5000 | 58 | 25 |
| Genetic combination top 100 | 166 | 30 |
| Genetic combination top 5000 | 142 | 43 |
| Genetic single top 100 | 149 | 30 |
| Genetic single top 5000 | 130 | 52 |
| **Total** | **1,380** | **381** |

The selected sets maximize independent-set size in the fractional relaxation. The auditable claim for integral entrant cuts is a feasible length lower bound. The experiment checks the prerelease qualification margin on the original roster and recomputes surviving competition ranks after any departure.

## Shared-cut inequalities

For a pair of directed comparisons and a departure that preserves all endpoints, let \(F_1,F_2\) be their original summed-lead vectors and \(G_1,G_2\) their summed-lead vectors after the departure, before entry. All vectors have one coordinate per criterion. Let \(e_i\) be the componentwise minimum entrant effect for comparison \(i\), allowing a separate cut for each comparison. Let \(e_{12}\) be the vector obtained by minimizing the sum of the two effects at a common cut in each case and criterion, then summing over cases. This common-cut minimum is computed directly from the four surviving endpoint orders, including ties.

Under a shared entry, a simultaneous loss can only occur at a nonnegative weight vector of sum one satisfying all five forms below.

\[
\begin{aligned}
 (4F_1-n)\cdot w&\ge0, & (4F_2-n)\cdot w&\ge0,\\
 [-20(G_1+e_1)-n]\cdot w&\ge0, &
 [-20(G_2+e_2)-n]\cdot w&\ge0,\\
 [-20(G_1+G_2+e_{12})-2n]\cdot w&\ge0 .
\end{aligned}
\]

The checker intersects the simplex with these forms using exact integers and the archived homogeneous double-description routine. An empty intersection rules out a shared loss. A nonempty intersection adds a conservative edge to the relaxation graph. Separate-placement screening uses exact simplex axes and two-axis qualification intersections. The final list checker replays every candidate pair under every departure that survives that screen.

## Replay from the checksum-pinned rank inputs

The bundled files use published method names and relative paths. Use Python and the archive's pinned NumPy, pandas and SciPy environment. The command takes the anonymous artifact root, the already available twelve raw ranking CSVs, and a directory with the result files.

```bash
python3 -B run.py --bundle ../bundle --inputs ../replay-full/inputs --work results --verify
```

The verifier checks raw CSV hashes, matches the original count tensors, reranks each surviving roster independently, checks the separate entrant effect by explicit placement, and then excludes all shared conflicts in the stored lists. To regenerate the selected lists and table, omit `--verify` and use a new work directory. The view CSV is `results/summary.csv`. Each view JSON lists the named directions and input digest.

This analysis addresses only simultaneous losses at the same weighting.
