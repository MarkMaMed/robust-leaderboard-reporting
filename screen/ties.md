# Arc Generalist no-replacement sensitivity to one published tie

The no-replacement 49-to-50 control admits two simultaneous strict reversals when the displayed aggregate order permits ties resolved by an external rule. A single tie between published positions 18 and 19 suffices under both missing-value conventions and with or without the three fixed Final proxy columns.

Restore displayed team 2 to the hypothetical 49-team roster, without adding or removing a replacement such as Final team 51. The two comparisons are (18, 20) and (19, 20). In the 49-team roster, team 20 beats each of teams 18 and 19 by two summed ranks. In the restored roster, each beats team 20 by one summed rank. Thus the comparison-specific changes are strict on both sides, even though teams 18 and 19 tie each other after restoration.

| Missing values | Fixed Final columns | 49-team rank sums, 18 = 19 vs 20 | 50-team rank sums, 18 = 19 vs 20 | Last displayed vs best hidden, 50 teams |
| --- | --- | ---: | ---: | ---: |
| Zero | None | 107 vs 105 | 111 vs 112 | 118 vs 247 |
| Last among displayed rows | None | 106 vs 104 | 110 vs 111 | 116 vs 244 |
| Zero | DES, PDS and MAE | 147 vs 145 | 151 vs 152 | 158 vs 214 |
| Last among displayed rows | DES, PDS and MAE | 145 vs 143 | 149 vs 150 | 156 vs 207 |

The witnesses match every public within-metric order and tie. The proxy worlds also match the exact competition ranks from the three specified Final columns for unshown teams. All four witnesses put the hidden teams strictly behind display position 25. These are feasible ordinal completions of the released data. The witnesses establish sensitivity to the order assumption and do not identify the organizers' unshown scores or tie-breaking rule.

## Minimality

For a restored team e and surviving displayed team i, let d(i) be the number of columns in which e strictly outranks i. Removing e decreases i's summed rank by d(i). For a<b, reversal with the required margins needs the restored difference S(b)−S(a) to lie between 1 and d(b)−d(a)−2. Each untied displayed boundary between a and b contributes at least one to that restored difference. A specified tied boundary contributes zero. Enumerating the removal and both pairs from the published metric orders leaves zero joint candidates under strict aggregate ordering. Allowing one tied boundary leaves exactly the candidate above under either missing-value convention. The four complete witnesses attain it. This establishes that one displayed tie is minimal.

The supplemental disjoint witnesses use four distinct comparison endpoints and preserve strict separation from the unshown teams. They use two tied adjacent boundaries in each seven-unknown model (the one tied group covers positions 5, 6 and 7), five in the zero/three-proxy model, and three in the last/three-proxy model. The five and three counts are witness sizes. Minimality for those two disjoint proxy variants has not been established.

## Reproduction

The verification commands use just Python's standard library. The supplied JSON files contain all 50 rank rows for each witness, in displayed order followed by unshown rows. The verifier checks the input digests, reconstructs every competition rank on both rosters, checks all order and margin conditions, and independently enumerates the strict and one-tie screens. Use the artifact's public_board directory.

```bash
python3 screen/weak_screen.py --public-board public_board --max-ties 1
python3 screen/weak_screen.py --public-board public_board --disjoint --certificate screen/witnesses_disjoint.json
```

To generate fresh one-tie witnesses using NumPy and SciPy instead of reading the supplied ones:

```bash
python3 screen/weak_screen.py --public-board public_board --generate --max-ties 1 --certificate generated.json
python3 screen/weak_screen.py --public-board public_board --max-ties 1 --certificate generated.json
```
