# Why the near-equal and full-simplex incidence counts are close

At the quarter-rank margin, the recorded independent batches gave 3,006 near-equal and 3,057 full-simplex affected view-draws out of 49,152 per policy (6.12% and 6.22%). The difference is a cancellation across views. Near-equal counts were higher in cellular OOD top-5000 (900 vs 501), genetic single top-5000 (788 vs 586), and chemical single top-5000 (827 vs 781). These three views added 647 near-equal affected draws relative to the full simplex. The other nine views subtracted 698, including 213 in cellular IID top-5000.

## Matched replay

For each view, we replayed the original batches and evaluated each Dirichlet vector $v$ at both $w=0.75u+0.25v$ and $w=v$. We independently reranked each leave-one-out roster by counting strict predecessors. The original family, view, eligibility-check and loss counts match `results/practice.csv` exactly. The generator resets to seed 7044 per view. Views with the same number of metrics share the same sequence, so the pooled counts do not establish independence across views.

| Seed-7044 batch | Near affected | Full affected | Both | Near only | Full only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Originally used for near | 3,006 | 3,142 | 460 | 2,546 | 2,682 |
| Originally used for full | 2,942 | 3,057 | 410 | 2,532 | 2,647 |

The matched counts reproduce the principal view-level differences. Only 460 of 5,688 view-draws affected under either policy in the first batch were affected under both. The second batch gives 410 of 5,589. For cellular OOD top-5000 the near/full matched counts were 900/496 and 892/501. For genetic single top-5000 the counts were 788/603 and 724/586. Chemical single top-5000 was almost even on the first batch (827/826) and favored near on the second (837/781).

## How a direction can fail at an intermediate weight

For each fixed direction and withdrawal, the original gap $F$ and retained gap $G$ are affine in $\rho$ along $w=(1-\rho)u+\rho v$. Loss requires both $F\geq 1/4$ and $G\leq0$. Their two inequalities can hold only in an intermediate interval. The near-equal family is a subset of the full simplex for a worst-case guarantee. As a sampling distribution, it puts all its probability on the smaller simplex. The portion of each simplex covered by loss regions may increase or decrease when the sampling simplex widens.

For cellular OOD top-5000, withdrawing baseMLP for three comparisons against scDisInFact (SCREEN, baseReg, or scPreGAN) accounts for 892 of the 900 near-equal affected draws in the first matched batch. SCREEN and baseReg qualify and fail in 482 and 419 near-equal draws, versus 65 and 121 full-simplex draws. In every one of those 482 and 419 near-equal failures the matched full-simplex weight retained a positive gap after withdrawal. For example, SCREEN's original and retained gaps were $-0.302$ and $-0.665$ at equal weights, $0.328$ and $-0.078$ at $\rho=0.25$, and $2.217$ and $1.681$ at $\rho=1$ along one sampled ray. The failure interval along that ray was $[0.2191,0.2834]$. For scPreGAN, the larger move can instead eliminate eligibility. On a sampled ray its gap before and after the same withdrawal moved from $(0.272,-0.076)$ at $\rho=0.25$ to $(-1.983,-2.219)$ at $\rho=1$.

For genetic single top-5000, withdrawing baseMLP erased the lead of GeneCompass over scouter in 228 near-equal and 65 full-simplex draws in the first paired batch. The corresponding figures were 195/71 for scELMo, 185/62 for GEARS and 137/47 for AttentionPert. In each of these comparisons all the near-equal failures regained a positive post-withdrawal gap at the matched full weights. Full-simplex weighting also reveals other directions. For baseReg over scouter it produces 145 affected draws in this batch, against zero near-equal draws.

For chemical single top-5000, chemCPA over baseControl lost its lead in 215 near-equal draws and 87 full-simplex draws in the first batch. Removing biolord alone explains 214 of the former cases. In each of those 214 the comparison fell below the original lead margin at the matched full weight. Full-simplex weighting uncovered chemCPA over trainMean in 205 draws, against zero near-equal draws. The view-level affected fraction is nonmonotone in this replay. The first batch gave 342, 827, 1,104, 935 and 826 affected draws at $\rho=0.10,0.25,0.50,0.75,1.00$, respectively.

The first batch's 3,006 near-equal affected draws include 2,515 across the three high-incidence top-5000 views discussed above. Together those views contribute 1,868 out of 3,057 original full-simplex affected draws.

## Reproduce

From the project directory:

```sh
export PYTHONPATH="$PWD/src"
export TMPDIR="$PWD/incidence/tmp" XDG_CACHE_HOME="$PWD/incidence/cache"
python3 incidence/replay.py
python3 incidence/examples.py
```

The matched counts are in `matched_views.csv`. The incidence sweep is in `radius_sweep.csv`. Direction and withdrawal counts, including reasons why the matched draw stops satisfying the two loss conditions, are in `matched_directions.csv` and `matched_triples.csv`. Numerical ray examples with both weight vectors and interval endpoints are in `examples.csv`. The individual affected paired draws are in `affected_draws.csv`, with zero-based draw indices.

