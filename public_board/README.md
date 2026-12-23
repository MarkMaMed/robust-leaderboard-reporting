# Independent rank-completion audit

Run these commands from the project directory.

~~~sh
python3 -B public_board/verify_completion.py public_board
python3 -B public_board/verify_proxy.py public_board
~~~

Both verifiers use only Python's standard library. They compute each competition rank directly as one plus the number of strictly better scores, including for the 26- and 50-row restrictions. Verification is independent of the witness generators and optimizer. The optional archive argument checks the Final and Generalist CSV inputs, cell by cell, against the official saved leaderboard HTML, including the `teamId` mapping.

## Source reconciliation

- Arc reports ranking 50 selected finalists on seven metrics and releasing the top 25. The archived official page contains a separate Final board with its first 100 positions and DES, PDS, and MAE. All 25 Generalist rows match a unique Final row in positions 1–50 by team ID and name. Their submission IDs differ. Across the overlapping rows the largest differences in the three numeric scores are 0.000123998 DES, 0.0007 PDS, and 0.00000379860 MAE. [Arc's 2025 wrap-up](https://arcinstitute.org/news/virtual-cell-challenge-2025-wrap-up) and [official leaderboard](https://virtualcellchallenge.org/leaderboard).
- The Table B1 CSV matches all 416 cells of the archived arXiv v1 table. After the two team-name aliases are mapped, 169 official non-null scores agree with Table B1 scores when rounded to the printed precision with half-up rounding. The six official nulls in Spearman #DEG are displayed as zero in Table B1. The published 182 criterion ranks and 26 rounded means reproduce under competition ranking on Table B1's 26 rows, including the post-hoc entry. [Lingshu-Cell preprint, Table B1](https://arxiv.org/html/2603.25240v1#A2.T1).
- In the original `table` mode the witness restriction exactly reproduces Table B1's 26 criterion vectors. The full-precision `zero` and `last` modes change 11 and 19 of the 182 visible rank cells relative to the rounded table. The entrant and cleopatra nevertheless retain visible sums 61 and 64 in every checked mode.

## Witness checks

Every pair has equal full per-criterion weak orders after removing the entrant. In each resulting 50-row world, the 25 published entries strictly follow their official positions and all 25 omitted rows fall below them in aggregate. Direct checks across all 8,925 pairwise relations of the 51-by-7 matrices found exactly four changed relations in every pair. In each case the entrant beats the official winner and ranks first in X, while the official winner beats the entrant and ranks first in Y. Both leads have a magnitude of 2/7 average rank.

| Input convention | Last published and best omitted sums before insertion | Entrant and cleopatra sums in X | Entrant and cleopatra sums in Y |
| --- | --- | --- | --- |
| Generalist only, Table B1 | 125 and 209 | 73 and 75 | 77 and 75 |
| Generalist only, zero | 124 and 209 | 73 and 75 | 77 and 75 |
| Generalist only, last | 119 and 209 | 73 and 75 | 77 and 75 |
| Final projection, hybrid or final, zero | 170 and 203 | 93 and 95 | 97 and 95 |
| Final projection, hybrid or final, last | 163 and 204 | 93 and 95 | 97 and 95 |

In the Generalist-only pairs, the four reversals involve one omitted row on DES, PDS, MAE, and Spearman #DEG. In the Final-projection pairs, the public DES, PDS, and MAE fix those comparisons across all 51 rows. The four reversals involve Final position 48 on Spearman #DEG and AUPRC and position 49 on Spearman LFC and Pearson delta. Projection uses the Final top 50 as the proxy roster. The `hybrid` projection uses Generalist scores for those three metrics where displayed. The `final` projection uses Final scores for all original 50 on those three metrics. Both use the remaining Generalist values and the displayed entrant scores. The entrant ranks third in each proxy Y, with xBio second.

The verifier rejected four controls that changed a canonical rank, swapped two visible competitors, set the worlds equal, or permuted two omitted identities in just one world.

## Minimality and scope

For seven equally weighted competition ranks, an average-rank lead of at least 1/4 requires an integer-sum lead of at least 2. Reversing that lead requires the signed difference of the two sums to move by at least 4. Competition ranks count strictly better rows, so changing one pair's comparison on one metric changes that difference by at most 1, except for a comparison between the entrant and official winner themselves. Their comparison on each metric is fixed by the common visible restriction. Four changed comparisons are therefore necessary and these witnesses attain the bound.

The two `last` conventions tie the displayed nulls at the bottom of the **visible** Spearman #DEG order. The original `last` pair has 15 omitted rows ranked lower. Each proxy `last` pair has five omitted rows ranked lower. Treat the fill as an ordinal convention among the visible entries.

The primary conclusion is conditional non-identification from the selected score restrictions, the published aggregate order, and competition-rank aggregation on a fixed incumbent roster after post-hoc insertion. Table B1's own 26-way lead reproduces. Arc's exact handling of ties and missing values, entrant eligibility, the physical feasibility of joint hidden metric values, and the counterfactual prize result remain open. The Generalist-only witnesses use the released Generalist and preprint data. The proxy witnesses additionally fix the three-metric Final projection under two source-precedence conventions. A fixed 50 with a post-hoc insertion defines the mathematical comparison here. Arc describes a selection step before Generalist ranking. [Arc's 2025 wrap-up](https://arcinstitute.org/news/virtual-cell-challenge-2025-wrap-up).


## Public replay

Open explorer_zh.html offline to change the four relations in either of two pairs and verify each of the 16 intermediate states. It is a Chinese reader companion. Rebuild with python3 public_board/explorer.py.

* The original public data come from the [2025 board](https://virtualcellchallenge.org/2025#generalist) and [Table B1](https://arxiv.org/html/2603.25240v1#A2.T1). The snapshot identifiers in snapshot_hashes.txt include the separate [organizer account](https://arcinstitute.org/news/virtual-cell-challenge-2025-wrap-up).
* To regenerate all three extracts, save the public board HTML as arc_vcc_2025_shell.html and the arXiv v1 HTML as lingshu_cell_arxiv_v1.html alongside extract_vcc_generalist.py in a scratch copy. Run that script and compare the three CSVs. Public sites may change. The Final extract contains only scores and positions. Its shown column is the corresponding Generalist position, with zero for an undisplayed team.
* Run python3 public_board/inspect_vcc_generalist.py for the 25-to-26 reranking. The script uses the rounded table, two normalized team labels and the stated missing-value convention.
* To construct new examples in a scratch copy use python3 public_board/completion.py and python3 public_board/proxy.py. The integer optimizer chooses among many possible arrangements. The bundled verification scripts need no optimization software or network. They check the supplied ordinal arrays independently. The integer witnesses establish feasibility in the abstract ranking problem only.

## The visible post-hoc insertion

Run `python3 public_board/visible_insertion.py` from the artifact root. The analysis first ranks the 25 incumbent rows using only their rounded values in Table B1. Seven equal weights mean that a quarter-rank threshold requires a summed lead of at least two. The 28 vulnerable directions among 283 eligible ones form 235 conflict edges. The stored seven-clique partition and seven independent directions certify that 262 reports are possible with at most one loss. Only after selection does the script score the post-hoc row. Its printed values cause zero failures among the 283, while a lead of one summed rank becomes a tie. The 25-row computation is a retrospective restriction of a published table, distinct from the official 50-finalist computation.

Run python3 public_board/strict9.py to check the reversal-only rule. The script enumerates all cut effects on each pair of vulnerable directions and verifies strict witnesses by reranking. Of 283 eligible comparisons, 268 cannot reverse. The 15 vulnerable vertices have 44 edges, a six-clique cover and a matching independent set of size six. Shared positions allow 274 reports, separate positions 269. The 13 directions whose minimum lead is exactly zero appear as zero-based pairs in strict.json.
