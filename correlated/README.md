# Joint failure with correlated entrant placements

Consider two or more directions in a competition-rank table with n explicit cases and g criteria. Fix the withdrawal and keep the endpoints of all tested directions. The entering rows have weight-independent legal placements given by a finite explicit source-to-sink DAG. An edge records cuts for a case or block. Paths assign each case once. An edge may impose cross-criterion restrictions and path transitions may impose cross-case restrictions. The checker uses two directions and one entrant.

## Exact feasibility

Let r be fixed. For criterion j, let O_j and R_j be the r-vectors of original and post-withdrawal rank sums. For each edge, form an integer effect vector a_j for each criterion. Each component is a sum, over the cells assigned to the edge, of the entrant's indicator of beating the trailing endpoint minus the indicator of beating the leading endpoint. For E explicitly listed entrants, sum these contributions over all entrants. Entrants' order relative to each other does not enter incumbent rank changes. For a path P, let A_j(P) be the sum of its edge effects in criterion j. Its post-update vector in rank-sum units is the weighted sum of R_j + A_j(P). Divide by n for mean ranks.

Write w = eta 1 + rho lambda, where eta = (1-rho)/g and lambda is a probability vector.

**Support.** Fix a legal path. The r original margins and r post-update loss slacks are affine in lambda. Orient them as lower bounds. If a feasible lambda uses s > 2r coordinates, restrict zero-sum directions to these coordinates. This space has dimension s-1 >= 2r. The map taking a direction to the changes in all 2r slacks has a nonzero kernel, or is onto and has a preimage of the all-ones vector. In either case choose a nonzero direction with no decreasing slack. Move along it until the first supported coordinate reaches zero. This endpoint exists because the direction is nonzero and zero-sum. Repeat. Strict loss slack stays positive throughout. The argument fixes the path and requires its admissibility to be independent of w. When rho=0, the uniform weights can be tested directly.

**States.** Enumerate nonempty S with |S| <= min(g,2r) for rho>0. For rho=0 take S empty. At each DAG node store the distinct weight-independent integer states of source prefixes. A state consists of the r-vector A_j for each j in S, and one r-vector Z = sum of A_j over j outside S. Start with all zeroes. Project each edge label to these same coordinates and add it when extending a prefix. Topological induction gives all and only the attainable projected states at each node. Distinct prefixes reaching the same node and state can share a record because each available suffix is identical for either prefix. Record one predecessor edge and state for witness recovery. A sink state gives post-update rank sums

    eta * (sum_j R_j + sum_{j in S} A_j + Z)
        + rho * sum_{j in S} lambda_j * (R_j + A_j).

The original rank sums are eta * sum_j O_j + rho * sum_{j in S} lambda_j * O_j. Test them against n*tau. Impose lambda >= 0 and sum lambda = 1 for rho>0. All loss inequalities are <= 0 for ties as losses. For strict losses, maximize a common scalar epsilon subject to each post-update rank sum <= -epsilon and keep original qualification weak. After obtaining a positive epsilon recover a path through the predecessor records and the rational weights from the LP. Conversely any feasible path supplies a projected sink state for the support of a sparsified witness. At rho=0 the sink tests are scalar comparisons.

Each supported component is in [-nE,nE]. Each unsupported aggregate component is in [-gnE,gnE]. These bounds apply to prefixes too, since every relevant prefix extends to a full path and does not assign a case twice. Trim dead nodes to remove irrelevant prefixes or reject their states. Thus a support of size s has at most (2nE+1)^(rs) * (2gnE+1)^r states per node. Multiply by the arc count to bound transitions and sum over the O_r(g^(2r)) supports. The sink LPs have constant dimension and polynomial bit lengths. This bound uses explicit rankings, paths represented by an explicit graph, and polynomially bounded integer effect magnitudes. If effects are arbitrary binary-encoded integers or E is a succinct binary cap, this counting argument is pseudopolynomial in the magnitudes. Weight-dependent placement legality breaks the fixed-path support argument.

## What remains of the interval frontier

In one unrestricted case-criterion cell with two directions and one entrant, enumerate cuts in the weak order. In either direction the possible effects are zero and one fixed sign of magnitude one. Hence the componentwise minima consist of one point or two points differing by (1,-1). Tied competition ranks use the cut after the tied group. This is a property of the full local cut set.

Under independent placements the minima add across cases and produce every unit step along a single interval. The graph can remove individual points of this interval and couple its coordinates to choices in other criteria. Local deletion of a dominated cut can remove an essential complete path. Componentwise-dominated complete paths can be discarded at nonnegative weights. At the same node, one prefix whose supported vectors and off-support total are jointly dominated by another can also be discarded because either can take the same suffix.

Three witnesses cover different failures.

- Repeat the two strict orders badc and acbd in the two criteria on every case. Force criterion 1 to use cut 1 in every case or cut 3 in every case. Criterion 2 uses the last cut. The attainable effects in criterion 1 are (-n,0) and (0,-n), omitting interior integer points when n >= 2. The same hole persists in an unsupported aggregate containing only that criterion.
- On one case use orders badc, badc, acbd, abcd across four criteria. At equal weights both old leads are 1/4. In the first two criteria force both cuts to be 1 or both to be 3. Each projected frontier consists of both adjacent minima. Their Cartesian product would admit one cut of each type and hence two ties. Every legal path leaves one post lead at 1/4.
- In one criterion take six cases bdac followed by eight acbd. The original sums are (4,4). A path using cut 4 on the first case, cut 2 on the next five, and cut 4 thereafter gives (-1,-1). Its only competitor uses cut 2 on the first case and cut 4 otherwise, giving (3,3). The first path uses a locally dominated choice in the first case and is the sole strict-loss witness.

## Tightness of four free coordinates

The four-criterion strict-order fixture below needs all four coordinates of lambda for ties as losses, for any rho>0. A single edge may require exactly its displayed cut profile, so this lower bound also holds with restricted path sets.

| Cases | Criterion 1 | Criterion 2 | Criterion 3 | Criterion 4 |
|---|---|---|---|---|
| 1 and 2 | abcd | abcd | abcd | abcd |
| 3 | bacd | bcda | bacd | abdc |
| 4 | bcda | dabc | dabc | abdc |
| Cuts in case order | 4413 | 4433 | 4413 | 4433 |
| Original gap sums | (-2,4) | (0,0) | (2,0) | (4,0) |
| Post gap sums | (-4,4) | (-1,-1) | (1,-1) | (4,-2) |

The original sum of the two gaps must be at least two at the quarter threshold. The path reduces the sum by exactly two at all weights. Both qualification constraints and both post-update constraints must be tight. The second original row fixes w1=1/4. The gap-1 drop is 1+w1-w4, so w4=1/4. The first original row fixes w3=1/4, and normalization fixes w2=1/4. There is no strict-loss witness in this four-case fixture.

A strict-loss variant repeats these four cases N times. Append three bdac cases with cut 2 and four acbd cases with cut 4, identically in each criterion. These seven cases add two to each original rank sum and subtract one from each post-update sum. Require this full path. Equal weights strictly qualify and reverse both leads. To bound all feasible weights, let a and b be the two original weighted rank sums of the four-case fixture minus one, and d=w1-w4. Then a,b >= -1/(4N), a-d < 1/N and b+d < 1/N. Consequently |a|,|b| <= 9/(4N) and |d| <= 5/(4N). Inverting gives

    w1 = 1/4 + b/4
    w4 = 1/4 + b/4 - d
    w3 = 1/4 + a/2 - b/4 + 2d
    w2 = 1/4 - a/2 - b/4 - d.

All four coordinates are within 67/(16N) of 1/4. For any fixed rho>0 choose N > 67/(4rho). All four weights must then exceed the floor eta, so all four free coordinates are necessary even when losses are strict. The checker uses rho=1 and N=17. This establishes sharpness for two directions.

## Fractional path flows

Fractionalize legal complete paths by using unit source-to-sink flows. On an acyclic finite graph, the feasible flow polytope is the convex hull of path incidences. For each fixed qualifying w, let the post leads of a flow be its two affine mean gaps and minimize the larger one. Let v_F denote the minimum also over qualifying w, and v_I the minimum using legal integral paths. The fractional relaxation gives v_F <= v_I. If v_F > 0 this rules out a tie loss, and v_F >= 0 rules out a strict loss.

**Failure of the independent-cell bound.** Use the repeated two-criterion badc/acbd lock described above. Put rho=1/6 and denote the first weight by t. Then t is in [5/12,7/12] and each original gap is 2-3t >= 1/4. Each legal path has worse post lead 2-3t. The midpoint of the two paths balances the gap reductions and obtains 2-7t/2. This is also the fractional lower bound from the average of both leads, which is constant over the path mixture at fixed t. Both objectives decrease with t. Thus v_I=1/4 and v_F=-1/24, with gap 7/24 for all n. The old maximum-weight bound is 7/(24n). The convex-hull relaxation admits a strict joint failure even though every legal path preserves a quarter-rank lead in at least one direction.

**A bound for explicit DAGs.** Fix qualifying w and clip the path-flow polytope by the halfspace where the first post lead is at least the second. The first post lead is affine on this piece. Apply the same argument to the opposite halfspace. A minimum can be chosen at a vertex of the appropriate clipped polytope. Every newly formed vertex lies on an original edge. Indeed, if the minimal original face containing the point had dimension at least two, its intersection with the active hyperplane would give a line through that point with feasible points on both sides. An original vertex gives a path witness. An edge point is a mixture of two adjacent paths P and Q. Rounding to whichever path has mixture coefficient at least 1/2 increases the worse mean lead by at most

    max_i |sum_j w_j * (A_j(P)[i] - A_j(Q)[i])| / (2n).

For adjacency, partition P and Q by their common vertices in topological order. On each interval where they use different arcs, they are internally vertex-disjoint. The minimal common face of their incidences consists of flows supported on their union, since all those arcs are positive at the midpoint. Along shared arcs such a flow is fixed at one. On every differing interval it chooses a split independently between the two routes. Therefore the dimension of this face is the number of differing intervals. Distinct paths are adjacent exactly when there is one such interval. Distinct parallel arcs form a differing interval with immediate rejoin, even when they have identical labels.

Let D be the maximum absolute signed rank-sum difference in the numerator over adjacent paths, tested directions, and allowed w. This gives v_I-v_F <= D/(2n), including the case of just one path, with D=0. An elementary upper bound B charges w_j once for each case-criterion cell of that interval on which either direction's effect differs. For one entrant the absolute difference in one direction in a given cell is at most one, because the local sign is fixed. Thus D <= B and the desired B/(2n) follows. For E entrants use E times this indicator bound or use D directly. Under independent choices on one layer per cell each differing interval is a single layer with parallel arcs, so B <= max_j w_j and the old bound follows. A fixed upper bound on B gives a fractional decision bracket. A fractional optimum below -B/(2n) certifies a strict integral joint loss.

To compute D, take extrema over the generating vertices of W_rho, which suffices for a bound over qualifying weights. For each such weight, maximize each direction's signed gap difference, using both signs. Start at any reachable and co-reachable node with two distinct outgoing arcs, counting their signed difference. Maintain the two current endpoints and the best signed score. On a synchronous layered DAG advance both sides until the first shared endpoint and stop. More generally, advance the earlier endpoint in a topological order and stop at equality. This latter rule also works for paths of different edge lengths or differing case schedules, since a side waits at a vertex until the other side either reaches or passes it. An internal shared vertex is always detected. Each transition adds the score of an arc on one branch or subtracts it on the other. A reachable common origin and co-reachable common terminal allow the two routes to be extended by the same prefix and suffix. This product DAG has polynomial size. To compute B itself with synchronous transitions, the aligned pair of arc labels can charge the weighted indicator directly. Matching cell differences across arbitrarily ordered or differently grouped blocks is not provided by that local synchronous rule. The signed D method still applies in that case.

**Sharpness with a bounded differing block.** For a positive integer a congruent to 1 modulo 4 take a independent blocks of seven badc cases in one criterion. Lock each block to cut 1 on all seven cases or cut 3 on all seven. Add p=(21a-1)/4 cases acbd with last cut, for a total n=(49a-1)/4. The initial rank sum of each direction is (7a-1)/2, exceeding n/4 by 7(a-1)/16. Each decision reduces one sum by seven. The fractional optimum balances reductions at 7a/2 each, so v_F=-1/(2n). Since a is odd, the integral optimum allocates at most (a-1)/2 blocks to one direction and can achieve that value, giving v_I=3/n. Adjacent paths differ on one seven-case block and B=D=7. The gap therefore attains B/(2n).

## Reproduction

Python 3.10 or newer with the standard library is sufficient.

    cd correlated
    mkdir -p tmp
    export TMPDIR="$PWD/tmp" PYTHONDONTWRITEBYTECODE=1
    set -o pipefail
    { python3 --version && python3 -u check_dag.py; } 2>&1 | tee check_dag.log

The checker uses rational active-set solves on the simplex. Its brute oracle enumerates every legal path and reranks the actual augmented orders, then tests all free coordinates. It shares the rational polytope routine with the projected DP. To check strict feasibility independently of a slack-variable implementation, it finds a vertex positive on each particular loss slack in the closed feasible polytope and averages the two vertices. The same checker compares the signed adjacent-path bound to brute enumeration of path pairs. Synthetic checks include weak incumbent orders, a departed method outside the tested directions, empty path sets, fixed and variable weights, parallel arcs, and block assignments. No external data or third-party packages are used.

