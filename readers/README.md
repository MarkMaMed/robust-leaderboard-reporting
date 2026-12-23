# One entrant and two readers

A conflict now requires one common update but allows the two original qualifications and corresponding failures to refer to different readers. Each reader uses the same weights before and after. We use the same twelve rosters, four settings, threshold and treatment of ties as the pooled quarter-rank audit. Endpoints must survive. The fixed original lead is computed before any entry or withdrawal.

| Reader domain | Optional exit | One reader | Across readers | Separate readers and separate positions | Retainable from stored one-reader lists |
|---|---|---:|---:|---:|---:|
| Full | No | 404 | 228 | 216 | 225 |
| Full | Yes | 365 | 218 | 213 | 217 |
| Near equal | No | 616 | 534 | 519 | 533 |
| Near equal | Yes | 580 | 513 | 504 | 511 |

Each entry is the sum of twelve separately optimized lengths. The final column takes the largest sublist of the archived one-reader solution that obeys the across-reader rule. Other one-reader optima can have different sublists.

## Reproduction

Run from the artifact root with a directory named inputs that contains the twelve public CSV files. The full replay creates such a directory.

    bash readers/replay.sh . replay-full/inputs replay-readers 4

The primary script writes 48 files with full edge witnesses. For the union graph each contains two vertex indices, the dropped index (−1 for none), two integer vectors normalized by their respective sums, and the common frontier step counts by criterion. The separate-position graph holds the departure fixed, replacing the single placement by two. The script solves both graphs and the induced graph on the archived one-reader solution with two different integer bound procedures.

At a fixed cut profile a worst surviving lead occurs at a corner of its own original qualification region. Clip a simplex by one margin to list those corners. If the two componentwise minimum post-update sums are l and h, the attainable minimal frontier gives sums l+k and h+c−k, where c counts tradeoff cells per criterion. The witness must pay at most −w·l in first-reader units and obtain at least v·(h+c) in second-reader units. At most four coordinates have non-baseline weights. For all others the coefficients coincide by reader, so their steps can be summed into one bounded integer. The program groups equal coefficient pairs and uses an exact fractional-knapsack bound on subdivided integer boxes. It checks 2,000 small random integer instances by full enumeration.

The separate verifier recomputes each corner list by homogeneous clipping and identifies tradeoff cells by the overlap or containment of half-open adverse intervals. It directly checks all 164,360 common-position witnesses. It reconstructs the separate-position edge sets and rejects all 5,114 eligible departure contexts behind the 1,332 extra edge occurrences using integer lattice bounds and linear combinations of the two inequalities on subboxes. Both algorithms operate on the same archived orders and share the mathematical frontier characterization. They do not draw a second sample.

