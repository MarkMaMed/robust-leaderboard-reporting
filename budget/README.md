# Bounds for reporting with up to three simultaneous losses

The twelve primary views contain 1,380 directed comparisons that can qualify at a quarter-rank lead under the full metric-weight simplex. We allow one shared entrant and at most one incumbent withdrawal. A claim loses only when its endpoints survive, its old lead is at least a quarter rank, and its new lead is nonpositive at the same weights. Every claim in a release uses one common weight vector and the same entrant placements.

| Allowed losses per view, release and common weights | Certified lower bound | Certified upper bound |
| --- | ---: | ---: |
| 1 | 365 | 365 |
| 2 | 478 | 836 |
| 3 | 569 | 1,097 |

These totals sum separately optimized or bounded lists for the twelve views. The one-loss optimum is the paper's existing result. The two- and three-loss bounds leave open the optimum and its gain from raising the budget.

## Lower bounds

The union of k disjoint one-loss lists has at most k losses in any common scenario. The generator retains the already certified optimal one-loss list for each view. It fills the other classes by repeated minimum-degree search with randomized tie breaking on the residual graph. An optional bounded independent-set search supplies more residual candidates. The generator may use different class partitions at the two budget levels.

The archived graph proposes the classes. To certify each class from the public ranks, the verifier checks every pair in that class across every exit retaining its two endpoints. It first eliminates a scenario if one claim cannot lose even against its individually strongest entrant. For any remaining scenario the saved nonnegative integer combination of necessary inequalities is strictly negative on each simplex axis. The inequalities include both original lead margins, the strongest losses individually, and the strongest sum of the two losses under a common cut. This certifies independence without assuming the archived edge set is complete. Across distinct certified classes, the verifier checks 7,366 pairs and 79,904 release contexts.

## Upper bounds

The generator starts from 39,410 archived pair witnesses. Each includes a shared weight vector, an optional withdrawal and the per-criterion integer effects of one common entrant on that pair. For each witness the generator reconstructs a cut in every case and criterion. It tries two deterministic assignments of the required frontier switches, from opposite case-order ends. For a fixed assignment, the cut picks the smallest or largest tied threshold that attains the assigned pair of rank increments. It then reranks the entire retained roster and collects all eligible claims lost under that single release. It also enumerates entrant copies of each incumbent at the simplex vertices and at the equal point under every withdrawal choice. These searches produce 14,501 distinct witnessed groups of size at least three, summed over views.

Every witnessed group S imposes |R ∩ S| ≤ k on a robust list R. Singleton groups impose their usual capacity of one. Within each view, the generator uses a linear program to propose nonnegative cover coefficients for these groups. It rounds the coefficients to integers on a common scale, then adds the exact uncovered amount to each singleton. After that repair, every claim has total covering coefficient at least one. Summing the capacity inequalities against the verified coefficients gives an upper bound equal to k times the non-singleton coefficient total plus the singleton coefficient total. The verifier computes the floor using integer arithmetic. Only 1,054 distinct witnessed groups enter the two certificates, and every one is directly checked by sorting and reranking. No capacity group rests on pairwise graph edges alone.

The candidate scenarios and the fractional cover can both leave slack in the upper bound. The lower construction also leaves room because a valid budget-k list can exist beyond a union of k one-loss classes. These are exploratory bounds under the original shared-entry policy and have no frequency interpretation.

## Replay

Run from the anonymous artifact root. The twelve pinned public rank CSVs are in replay-full/inputs after the full artifact replay. The shipped certificates depend on the base artifact's entrant_certificate/check.py and its original one-loss certificates. Check the new bounds without an optimization solver:

    python3 -B budget/run.py --bundle . --inputs replay-full/inputs \
        --output budget/output --verify

The verifier reads each saved shard, recomputes the ranking and checks the selected classes, each shared release and every integer cover coefficient. It also checks the k=1 upper trace from the original certificate. It checks the per-view and total rows against output/bounds.csv. The same script can verify selected views with --tags. Python 3.10 or newer and NumPy are required for verification.

To regenerate the search and certificates, use the NumPy and SciPy versions listed in the base artifact and compile the base independent-set solver with GNU C++17:

    g++ -O3 -std=c++17 templates/independent.cpp -o budget-independent
    python3 -B budget/run.py --bundle . --inputs replay-full/inputs \
        --output replay-budget --solver ./budget-independent

This optional step requires the frozen entrant/*.simplex.json.gz records. The solver affects only the proposed lower classes and is optional. The saved certificates and independently recomputed bounds determine the guarantees. Exact cover coefficients or chosen witnesses can vary with numerical solver versions. The generation limits the residual independent-set search to 5,000 nodes per invocation. Generation took under two minutes on the audit server, and the verifier needs only the saved supporting releases and lower-bound exclusions.

Each gzip shard contains the direction indexing and class partitions, nonnegative integer nonedge certificates, shared release witnesses and cover coefficients. A shared release witness stores the withdrawn method index (-1 for none), integer weights proportional to the metric mixture, and an optional byte matrix encoded with Base64. The byte matrix is one entrant threshold per case and criterion in row-major order, using the original CSV's complete-case ordering. An absent matrix represents a release without entry. A retained incumbent gains one competition-rank position when its original score order follows the entrant threshold strictly. The NumPy sorting verifier independently recomputes this effect.

The input SHA-256 manifest uses paths relative to the directory containing inputs/. File SHA-256 checks for the frozen budget outputs can be run inside this directory with sha256sum -c SHA256SUMS.

