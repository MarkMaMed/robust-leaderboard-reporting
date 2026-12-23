# Strict-reversal replay for one entrant

This audit uses all twelve cleaned primary scPerturBench ranked views. A direction qualifies at an original lead of at least one quarter of a mean rank, with both endpoints surviving the release. It fails when the subsequent gap is strictly negative. A common weighting and, in the exact graph, a single set of entrant placements across cases and criteria must give both reversals. Both limits apply up to the named numbers of entries and departures.

| Weights | Cap | Eligible | Safe | Separate-position optimum | Exact greedy | Exact optimum | Exact edges | Separate-position edges |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Full simplex | One exit | 1,380 | 1,021 | | 1,260 | 1,261 | 378 | |
| Full simplex | One entry | 1,380 | 204 | 364 | 395 | 404 | 33,355 | 37,861 |
| Full simplex | Both | 1,380 | 193 | 333 | 358 | 365 | 39,410 | 41,087 |
| Near equal | One exit | 958 | 918 | | 948 | 948 | 15 | |
| Near equal | One entry | 958 | 507 | 591 | 614 | 616 | 4,065 | 4,894 |
| Near equal | Both | 958 | 480 | 561 | 578 | 580 | 5,306 | 5,896 |

Each per-view eligible direction, individually vulnerable direction and exact conflict edge agrees with the archived ties-count audit. The independent-position relaxation loses one edge in each full-simplex case with entry. Each separate-position optimum stays the same. In cellular IID top-5000 without exit, the removed edge pairs CellOT over scGen with scGen over inVAE. In cellular OOD top-5000 with optional exit, it pairs biolord over CellOT with scGen over biolord. A rational active-boundary check rechecks their original weak witness and rules out simultaneous strict reversal for every applicable exit choice, including no exit.

The exact search keeps the integer Pareto frontier per criterion and clips its box relaxation in homogeneous simplex coordinates. It initially clips by the weak versions of the two strict endpoint bounds and the strict invariant-sum bound. A box can survive pruning only when each required strict form is positive at some vertex of this closure. The vertices witnessing the required slacks can differ. Taking a positive combination of those vertices gives simultaneous slack. Singletons test the original two strict loss rows at one common weight. Larger surviving boxes either yield an integral placement witness or split until singleton. All inputs to the clipping and witness predicates are integers.

The verifier reconstructs the entrant's case-by-criterion threshold scores, reranks directly from the source orders, and checks the two original margin and two strict loss inequalities. It also checks individual reversals and bounds the largest independent set separately. An independent rational boundary enumeration checks all entrant sums on 600 small fixtures in the two weight domains. Three additional fixtures cover fractional feasibility without an integral witness, strict feasibility achieved between vertices and a loss fixed to zero. The separate-position run recomputes each survivor score and each claim's adverse entrant threshold directly from the raw orders and certifies its optima.

## Replay

Use Python 3.10 or later and the artifact's NumPy and pandas requirements. Obtain the twelve public performance CSVs as described in the artifact's full replay. Put strict.py, run.py, verify.py, relax.py, compare.py, replay.sh and this readme in one audit directory. Run from the artifact root, using its raw input directory as the second argument.

    bash entrant_strict/replay.sh "$PWD" "$PWD/replay-full/inputs"

To check one view and domain, append --tags chemical_combo_100 --spaces simplex. A partial run verifies its witnesses and optima but emits no pooled summaries. The archived ties-count witness files and entrant/relaxed_only_edges.json.gz support the final comparison in a full run.

The replay writes tmp/, cache/ and results/ under the script directory. views.csv and totals.csv summarize the strict exact graph. Their relaxed_ counterparts summarize the separate-position graph. rule_comparison.csv compares direction and edge identities with the ties-count archive. relaxed_weak_only.csv identifies the two strict exclusions and the number of exit choices checked independently. Each per-view gzip JSON stores its eligible directions, strict integer weight witnesses, and optimal selections. relaxed_only_edges.json.gz stores the strict relaxation edges absent from the exact graph. relaxed_lists.json.gz stores the corresponding optimal selections.
