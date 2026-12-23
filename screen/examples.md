# Independent Arc boundary examples

Copy `demo_verify.py` to the anonymous artifact's `screen/` directory and run from the artifact root.

```sh
python3 screen/demo_verify.py
```

The script reads `boundary.json`, `zero_proxy.json`, and `last_proxy.json` from `screen/`, plus the displayed Generalist scores and `final50.csv` from `public_board/`. It uses the standard library. It reconstructs actual 49-survivor rosters plus Final #51, and re-ranks each against the same restored 50-row roster. It tests every pair among the 24 visible survivors. Scores are equally weighted by metric. Teams and pairs below use one-based published Generalist places. Each pair gives the winner after restoration followed by the winner before restoration.

| Missing convention | Changed incoming metric | Off to on cut | Restored team | Qualified reversals off to on |
|---|---|---:|---:|---|
| Zero | Spearman LFC | 0 to 18 | 1 | 0 to 2, pairs (2, 3) and (19, 21) |
| Last within displayed rows | Spearman LFC | 0 to 18 | 1 | 0 to 2, pairs (2, 3) and (19, 21) |
| Zero | Spearman LFC | 23 to 22 | 1 | 0 to 2, pairs (19, 20) and (19, 21) |
| Last within displayed rows | Spearman LFC | 23 to 22 | 1 | 0 to 2, pairs (19, 20) and (19, 21) |
| Zero | Spearman DEG | 17 to 16 | 3 | 0 to 2, pairs (6, 7) and (19, 20) |
| Last within displayed rows | Spearman DEG | 19 to 18 | 1 | 0 to 2, pairs (6, 7) and (19, 20) |

A cut counts distinct displayed score tiers that precede the entrant. The 23-to-22 move crosses only displayed team #19. In both conventions, the two before-restoration margins rise from 1/7 to 2/7, and the restored margins favor team #19 by 1/7 and 2/7. The script provides an exact numerical Spearman LFC score completion for the unshown teams and exact candidate entrant scores in both histories. The completion preserves every published LFC value and remains fixed across the two histories.

The Spearman LFC column has 25 distinct displayed values. Crossing one displayed score tier in this metric changes the rank-sum difference only for comparisons that contain the team at that tier. Any two newly qualified reversals must therefore share that endpoint. The two Spearman DEG checks give endpoint-disjoint reversals by crossing one tier shared by the six teams with missing displayed Spearman DEG. The missing-tier placement follows the respective zero or displayed-last convention.

World identities, exact synthetic #51 LFC scores, and observed rank-sum gaps are in `results.txt`. These are conditional ordinal completions of the reported public ranks and the specified Final proxies.

