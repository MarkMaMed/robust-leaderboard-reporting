# Verifying separation near equal weights

Use the following commands from the artifact root. Both rely only on the Python standard library.

    python3 readers/budgets/check_restricted.py
    python3 readers/budgets/check.py

The paper uses one construction for both weight domains with m = 2000r+1. The first check tests its signal counts, feasible margins in the smaller domain, selected lead spacing and worst matching slack. On the full simplex the within-group endpoint is four times the restricted endpoint. The least eligible positive endpoint within the group is 252/1002 for the full simplex and 251/1002 for the restricted domain. All directions against the distinguished method can attain the required margin on the smaller domain. The matching calculation applies to both. The second script checks the sign-string enumeration and also an alternative full-simplex construction with fewer methods. It is that separate construction that is described below. Both are existence proofs. No claim is made that the bounds on the number of rows are practical.

# Independent check of the full-list separation for larger loss budgets

For each fixed budget 2 <= k <= 7 and integer r >= 2, the construction below gives a two-criterion table of m = 101r + 1 methods with O(log m) strict case orders per criterion. Weights range over the full simplex, and a direction qualifies when its old lead is at least 1/4. Under one insertion and zero withdrawals, a feasible per-reader report has at least r directions, even counting ties as losses. An across-reader report has at most 4k^2 directions, even requiring strict reversals. Both optima range over every eligible direction. Every direction used in the upper-bound witnesses has old lead 0.251 and new lead at most -0.001 at its own reader's weights.

## Signal and exact qualification

Write s = k + 1, p = 1/101, and L = 101r. Use a multiple B of 100 independent uniform permutation blocks, each supplying an order and its reverse on two cases, identically on both criteria. Add B/50 signal cases. Their fraction is p and their count is even. On criterion one the signal order is a_1 through a_L followed by b. On criterion two put b first, then give the a_i forward and reverse orders equally often. Every block cancels its old rank differences on each criterion.

With x the weight on criterion one, the old a_i over b lead is

```text
F_i(x) = (p/2) [(3L + 3 - 2i)x - (L + 1)].
```

A direction between two a_i has old lead zero at x = 0 and an integer multiple of p at x = 1. For either orientation involving b the endpoint leads have opposite signs. The positive endpoint is a multiple of p/2 in all cases. The smallest such multiple at or above 1/4 is 51/202, which exceeds 251/1000. Every eligible direction therefore attains the latter exact level at a weight in the simplex. This covers incidental directions as well as the weak-list directions.

## Per-reader report

Select a_i over b at indices 1, 102, ..., 101(r - 1) + 1. All qualify at x = 1. Any qualification entails x > 1/3 because F_i(1/3) = -pi/3. For each neutral block, a single insertion lowers an individual lead by at most one summed rank per criterion because the two endpoint orders are reversed. Signal cases can hurt a_i over b only on criterion two. The decrease at any weights is at most (1 - p)/2 + p(1 - x) < 1/2 + p/6 whenever a selected direction qualifies. A failure including ties requires its original lead to lie in [1/4, 1/2 + p/6). Consecutive selected leads differ by 101px = x > 1/3 at such weights, larger than the band's width 1/4 + p/6. At most one selected direction fails at any common weight, for every admissible placement.

## Across-reader witnesses

All cuts specified here apply identically on the two criteria. Put the entrant last on signal cases. For any one target group of s directions, the cuts describe one entrant, with independently allowed positions across cases. Consequently each direction experiences the same decrease at every weight. Its direction-specific weight can be chosen solely from its old qualification equation.

For an s-star with a shared winner, insert immediately before that winner in each of the two orders in every block. Each leaf is ahead of the center in exactly one order, and its lead decreases by a net unit summed over the block. For a shared loser, insert immediately after that loser in both orders. Each leaf is behind the center in exactly one order, producing the same net decrease. In either case the decrease per case is (1 - p)/2, above 0.252.

For a matching of s directions, ignore all other endpoints. A prefix contributes +1 per included loser and -1 per included winner to the total decrease. The rank change for one direction equals the indicator that its loser belongs to the prefix minus the indicator that its winner belongs to the prefix. Choose the earliest prefix maximizing the total independently in the two orders. Any chosen prefix of target endpoints can be realized by a cut of the full order. For example, take the cut after the last included target endpoint, or the start of the order for the empty prefix.

A uniform permutation gives a uniform balanced sign string of length 2s. For its maximum prefix sum M, reflection after the first visit to j sends bridges attaining j to paths ending at 2j. Thus P(M >= j) = C(2s,s+j)/C(2s,s). Relabeling the s matched pairs preserves the maximum and its earliest attainment. Each pair has the same expected decrease, namely mu_s = E[M]/s per neutral case, and 2mu_s per block. Within a block the decrease of any individual direction lies in [-1,1], since the endpoint order flips. The expected per-case decrease after including the signal cases is (1 - p)mu_s.

For s <= 8 the smallest expected per-case decrease is (100/101)mu_8. Its excess over 0.252 is exactly 79763/64993500. Set gamma = 2mu_8 - 2(0.252)/(1 - p), which is positive. For one direction in one specified matching, Hoeffding bounds the probability of a realized decrease below 0.252 by exp(-B gamma^2/2). The blocks are independent for this fixed direction and matching. There are at most s m^(2s) direction-matching tests. Take B a multiple of 100 strictly exceeding 2(2s+1) log(m)/gamma^2. The union bound is then below one, which gives a single table with successful witnesses for every matching. This choice gives O(log m) cases for fixed k. A separate insertion can witness each matching or star, with all its directions reversed together at their own weights.

## Counting and range

In a feasible across-reader list each vertex has at most k outgoing and k incoming arcs, since either larger degree gives a jointly failing star. Its underlying graph has matching number at most k, since any s disjoint edges give a jointly failing matching after choosing a listed orientation for each edge. The endpoints of a maximal matching form a vertex cover of size at most 2k. Summing the in-plus-out degrees over this cover upper-bounds the number of listed arcs by 4k^2. This also handles a list containing both orientations of an unordered pair.

Writing A_s = 4^s/C(2s,s), the expected decrease is mu_s = (A_s - 1)/(2s). Since A_(s+1)/A_s = (2s+2)/(2s+1) and A_s >= 2, mu_s is strictly decreasing. The boundary values are mu_8 = 26333/102960 > 1/4 and mu_9 = 53381/218790 < 1/4. Thus s = 8 is the largest value supported by the uniform-block expected total-decrease argument with neutral signal placements. The per-order maximizing prefix attains the largest total decrease of that order. Other block distributions, criterion-dependent cuts, or active signal placements leave the range of larger budgets open.

If the signal fraction is p = 1/(4d + 1), then at s = 8 the exact requirement for positive expected slack over the threshold is p < 593/26333. The smallest integer d that qualifies is 11, with excess 2/26325 at p = 1/45. The main construction chooses d = 25 to give the larger explicit pre- and post-update margins above.

## Exact checks

Run `python3 readers/budgets/check.py` from the project directory. It enumerates every balanced sign string through s = 9, checks reflection counts and exact expected decrease, and reranks all 40,320 labeled order-reverse blocks at s = 4. It checks shared-winner and shared-loser losses at every center position for s = 3 through 8. It derives old margins from exact signal ranks and checks each eligible direction at r = 2 and r = 3, as well as disjoint failure intervals for the selected directions. The existence of one simultaneously good random table for each m follows from the bound above.
