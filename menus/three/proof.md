# Finite-reader separation for path-constrained releases

For integers r ≥ h ≥ 2, use incumbents A_1 through A_r and B, three criteria, and h admissible readers. Set H=2h+1, M=6H², C=3H², T=M(r+1), p=T−2 and n=4(T−1). For reader b in {1,...,h}, use weights

w_b = (b/H, b²/H², 1−b/H−b²/H²).

Each weight is positive since b/H<1/2. Each case has weight 1/n. All three criteria have the same incumbent order in every case. Use p copies of an order with B first and the A methods in index order, and p copies of its complete reversal. For each i, use M copies of the order (A other than A_i in index order, B, A_i) and M copies of its complete reversal. Finally, use M copies of each A-index order followed by B, one in ascending A order and one descending. There are 2(p+rM+M)=n cases.

Every complete reversal pair contributes the same summed rank to every incumbent. In each of the final pairs, B has rank r+1 in both cases, while the sum of the two A_i ranks is r+1. Thus A_i leads B by T in summed rank units, and every two A methods have equal summed ranks. The quarter-rank qualification threshold is n/4=T−1. The eligible directions at each reader are precisely the r directions A_i over B.

## Entrant paths

The entrant is determined by a path in a layered directed acyclic graph. State (i,t) records that i candidates have been considered in index order and labels 1 through t have been used. The skip arc advances to (i+1,t). For t<h, the selection arc advances to (i+1,t+1) and assigns label t+1 to A_(i+1). Every state at layer r is terminal. There are at most (r+1)(h+1) states and twice as many arcs. The set of selected candidates can be any subset of size at most h, with its labels assigned in increasing candidate order.

In the first T−C of the original B-first cases, put the entrant immediately after B on every criterion. This is feasible because T−C≤p. In all remaining cases the default entry rank is last on each criterion. If a path selects A_i with label a, override the default in its private forward group. On criterion j, put the entrant immediately after B in the first C+u_(aj) of its M forward cases, where

u_a = (1−2a²+4aH, 1−2a²−2H², 1−2a²).

The three counts are integers in [0,M]. In particular a<H/2 gives 2a²<H²/2 and 4aH<2H², so every count is positive and bounded above by 5H²+1≤6H². The two private groups for different candidates are disjoint, so the selected overrides define a single entrant for the path.

The baseline decreases every reported direction's summed lead by T−C. The private forward block for i has B ahead of A_i alone among the A methods. Its override therefore decreases only that direction. An unselected direction has updated lead C. If label a is assigned to i, the updated lead at reader b is

C−(C+u_a·w_b) = −u_a·w_b = 2(a−b)²−1.

The identity follows from u_a·w_b = 1−2a²+4ab−2b². The direction reverses strictly for b=a and retains a positive lead for every other menu reader. The weak convention that counts a tie therefore gives the same failures as the strict convention.

## Optimal list lengths

An individual reader loses at most one comparison on every path because its label occurs at most once. For every per-reader budget k≥1, all r directions are feasible. For budget zero, a nonempty list fails under a path selecting any one of its directions.

Across readers, the failed directions on a path are exactly its selected candidates. For any proposed list of size L, the largest number of failures on a path is min(L,h), attained by selecting that many listed candidates. Therefore the optimal across-reader list length is k for 0≤k<h, and r for k≥h. In particular, the upper bound when k<h uses a path that selects any k+1 reported directions.

The guarantee is over the specified finite reader menu and the specified entrant paths. The restrictions have concrete effects. Extending to continuous weights allows two consecutive labels to fail for the weight obtained by substituting b=a+1/2; both updated leads are −1/2. Allowing arbitrary placements lets an entrant follow B in all p B-first cases and all M private forward cases for each A_i. Every direction then loses at any menu reader because its total decrease is p+M>T.

