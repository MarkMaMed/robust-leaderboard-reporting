# Eligibility margin sensitivity for one entrant and an optional withdrawal

The shared-entrant optimum exceeds the independent-position optimum at all six original lead margins. At the quarter-rank control, the graphs reproduce the archived 365 versus 333 report sizes, 39,410 versus 41,088 conflict edges, 1,380 eligible directions and 193 individually safe directions. The raw-rank checker also matches the archived eligible, individually vulnerable and edge identities within each view.

| Original margin | Eligible | Individually safe | Shared integer | Independent positions | Shared gain | Shared integer edges | Shared fractional edges | Independent edges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1/10 | 1,406 | 183 | 334 | 312 | 22 | 46,768 | 46,768 | 47,671 |
| 1/5 | 1,385 | 190 | 352 | 324 | 28 | 42,252 | 42,252 | 43,395 |
| 1/4 | 1,380 | 193 | 365 | 333 | 32 | 39,410 | 39,410 | 41,088 |
| 13/50 | 1,377 | 194 | 366 | 334 | 32 | 38,764 | 38,764 | 40,619 |
| 3/10 | 1,372 | 198 | 374 | 343 | 31 | 35,839 | 35,839 | 38,823 |
| 1/2 | 1,326 | 263 | 571 | 500 | 71 | 12,745 | 12,746 | 22,726 |

Each total sums twelve separately optimized lists from the cleaned public ranking views. Each selected list allows at most one qualified claim to fail at any fixed weight vector and release. The original lead must meet the inclusive margin in mean rank units. Both original endpoints must survive. Tying after the release counts as failure. We allow the full simplex of criterion weights, one entrant, and at most one withdrawal. Ranking the entrant last everywhere represents no entry. Independent positions give the two claims different entrant cuts while keeping the departure and weights common. The shared cuts are ordinal possibilities on these fixed tables.

The shared fractional and integer edge identities agree at the first five margins. The half-rank check adds one fractional edge, with the shared fractional optimum still at 571. On cellular OOD top-100 the edge connects CellOT over scPreGAN and SCREEN over baseControl after scDisInFact leaves. The certificate independently excludes the other ten release contexts and enumerates six rational vertices for the remaining context. Any integer placement must have reference-weighted increment 18/5 under the reference weights (2/5, 2/5, 0, 1/5, 0, 0). All 55 candidate assignments to the three positively weighted criteria keep the first post-update gap positive at every vertex, even allowing the other three integer counts to be zero. The lower bound is 434111/22736243 in summed rank units. See [the exceptional edge certificate](results/fractional_certificate.json).

## Reproduce

Use Python 3.12 with NumPy, pandas and SciPy from the artifact requirements. The audit requires the published artifact bundle and the original twelve public performance CSVs for the pinned revision. The bundle's `sources.json` records their sources and SHA-256 hashes. Obtain the CSVs through the artifact's documented replay. From this directory run the graph search and its verifier.

```bash
bash replay.sh /path/to/bundle /path/to/pinned-inputs
bash verify.sh /path/to/bundle /path/to/pinned-inputs
```

The six margins run together once per view. The full graph run takes several minutes. Append `--tags chemical_combo_100` to each command for a short end-to-end smoke test. With `--tags`, the verifier emits the requested view records. Run the verifier without view selection after all twelve graph files are available to produce the pooled CSV files and exceptional-edge certificate. All writes go under this directory. No downloads, fitting or changes to the source rankings are needed.

`sweep.py` computes old rank-sum qualification slacks as `denominator × gap − numerator × n`. Each surviving departure is screened at the given margin by exact integer halfspace clipping. For a fixed pair and criterion, the entrant's integer frontier consists of unit transfers between the two gaps. The bounding test adds the least attainable sum of the two gaps to the two independently adverse bounds. It is exact for the shared fractional placement model. The shared integer search tests integer witnesses and splits the remaining boxes. It passes the actual qualification rows into the support-four fallback. Every positive edge has one homogeneous weight vector and one common exit. In the integer graph the weight vector is accompanied by attainable integer cut sums. An edge at a stronger margin also satisfies every weaker margin.

`verify_graph.py` independently parses the pinned raw files, reranks survivors, tests the stored edge witnesses, and reconstructs the actual cut effects for the integer graph. It checks the three graph inclusions and the successive vertex and edge inclusions on named claims at every margin. It examines all permitted releases for every selected pair and uses integer separation certificates to check the lower bounds. It replays clique partition and branching bounds independently of the list optimizer. `verify_fractional.py` provides the separate integral exclusion proof for the fractional-only case. `report.py` builds the CSV files and checks the pooled control.

## Evidence

- [Pooled results](results/totals.csv) and [view-by-margin results](results/views.csv).
- [Selected lists](results/selected_lists.csv) with one named claim per row and one optimal list per view, margin and policy.
- [List verification counts](results/verification.csv) and [verified input hashes](results/verified_inputs.csv).
- [Fractional-only edges](results/fractional_only_edges.csv) and [the exact certificate](results/fractional_certificate.json).
- The compressed `results/<view>.json.gz` records use fixed zero-based claim IDs across margins. Each claim points to two zero-based incumbent IDs in `names`. Each edge record has two claim IDs, the highest margin index with a witness, the exit ID or −1, homogeneous weights in criterion order, and cut sums if applicable. The adjacent `<view>.verified.json.gz` files record the verification counts.
- [Frozen protocol](PLAN.md), [protocol checksum](PLAN.sha256), [implementation issues](ISSUES.md) and [artifact checksums](SHA256SUMS).

