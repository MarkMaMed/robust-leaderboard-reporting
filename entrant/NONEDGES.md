# Independent certification of the selected one-loss lists

The verifier checks every pair of directions within each published entry-only and entry-plus-withdrawal list. Each direction must qualify at the same weights in the original roster with a lead of at least one quarter of a rank. A tied post-release lead counts as a loss. Endpoint survival is required. The no-entry case is covered by allowing the entrant to take the last position in every case and criterion.

| Weight domain | Policy | Lists | Selected pair occurrences | Pair–roster contexts | Individual exclusions | Integer separations |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Full simplex | Entry only | 12 | 7,742 | 7,742 | 5,934 | 1,808 |
| Full simplex | Entry plus withdrawal | 12 | 6,353 | 68,820 | 57,160 | 11,660 |
| Near equal | Entry only | 12 | 18,661 | 18,661 | 18,144 | 517 |
| Near equal | Entry plus withdrawal | 12 | 16,642 | 183,493 | 180,627 | 2,866 |
| Total | | 48 | 49,398 | 278,716 | 261,865 | 16,851 |

The script reads only the ordered directions and selected lists from the stored records. It parses the public ranking CSVs separately, applies the stated case and roster cleaning, independently identifies eligible directions, and recomputes competition ranks for each roster. The first check lets one direction face its individually best entrant. An exact scan of the axes and threshold crossings excludes a context if either direction cannot qualify and lose.

For the remaining contexts the script imposes five necessary weak inequalities at one weight vector. Two qualify the original directions. Two require each release lead to be nonpositive under its individually best entrant. The fifth requires their sum to be nonpositive under a shared entrant. Its coefficient combines the surviving incumbents’ leads with the minimum sum of the two rank-gap changes over cuts at the endpoints in each case.

Express the five inequalities as `A u ≥ 0` on simplex coordinates `u`, using `w = 3·1/(4g) + u/4` in the near-equal domain. A tiny linear program proposes nonnegative row multipliers. The script converts them to integers and verifies that their row combination is strictly negative in every coordinate using Python integer arithmetic. This excludes all simplex weights. The exact check controls the outcome, and an unproved context terminates the script. Every remaining context was excluded by these necessary inequalities. The reported scope is feasibility of the selected lists. The separate edge-witness and clique-bound verifiers certify the size upper bounds.

After obtaining the 12 original CSVs through the documented full artifact replay, run from the artifact root with NumPy and SciPy from the bundle requirements.

```sh
python3 entrant/nonedges.py --inputs replay-full/inputs --output replay-full/entrant-nonedges.csv
cmp entrant/nonedges.csv replay-full/entrant-nonedges.csv
```

The script reads the original compressed list records alongside it. Pass an absolute input directory with the same CSVs if they are stored elsewhere. The replay takes about 13 seconds in the audit environment. The validation also checked 256 weak-order profiles by direct cuts, exact boundary touching, and rejection of 48 deliberately inserted graph edges.
