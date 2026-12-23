# Reporting from all eligible directions is NP-hard

Selecting the largest set of reported comparisons with at most one loss under any single withdrawal is NP-hard with one criterion, three strict orders and a quarter-rank margin, when the candidate list contains every eligible direction.

## Original methods and orders

Start with a simple cubic graph on vertices \(1,\ldots,p\) and orient its \(r\) edges arbitrarily. Number the edges \(1,\ldots,r\). Use original methods \(a_v,b_v\) for each vertex \(v\), a comparator for each edge \(e\), and private dummies \(d_{v,h}\) for \(h=1,2,3\). Index the dummies by \(\delta(v,h)=3(v-1)+h\). There are \(m_0=5p+r\) original methods.

- Order 1 lists vertex blocks in increasing \(v\). Each block lists \(a_v\), the comparators of outgoing edges in increasing edge index, and \(b_v\). The dummies follow as singletons in increasing \(\delta\).
- Order 2 uses the same block and dummy order, with incoming edges in place of outgoing edges.
- Order 3 lists vertex blocks in increasing \(v\). Each block is \(b_v,d_{v,1},d_{v,2},d_{v,3},a_v\). The edge comparators follow as singletons in increasing edge index.

For each intended direction \(a_v\) over \(b_v\), the summed lead across orders is \(2+\deg(v)-4=1\). Its mean lead is \(1/3\). Exactly the three incident edge comparators erase the lead under one withdrawal. Each appears between the endpoints once in the first two orders. A private dummy lies between the endpoints in the third, reversed order and its withdrawal increases the lead. All other surviving third-method withdrawals leave the lead unchanged.

## Spacer blocks and slot assignment

Add \(T\) spacer blocks of nine methods each. All three orders list the spacer blocks in the same order. Across the three orders, the internal zero-based positions of member \(i\in\{0,\ldots,8\}\) of each spacer block are
\[
i,\qquad b_i=(i+4)\bmod 9,\qquad 12-i-b_i .
\]
These are three permutations. In the third, \(i=0,\ldots,4\) gives the even positions in descending order and \(i=5,\ldots,8\) gives the odd positions in descending order. Each member has summed internal one-based rank 15.

Insert original vertex blocks and singletons at slots between spacer blocks, preserving their order in each case and keeping each vertex block intact. Slot \(x\) follows the first \(x\) spacer blocks. If original method \(i\) has slots \(x_{i,1},x_{i,2},x_{i,3}\), its summed rank is
\[
R_i+9(x_{i,1}+x_{i,2}+x_{i,3}),
\]
where \(R_i\) sums its original three ranks. Every member of spacer block \(j\), numbered from zero, has summed rank \(27j+15+C_j\), where \(C_j\) counts original-method appearances across the orders in slots \(x\le j\). Hence \(0\le C_j\le3m_0\), and the spacer block scores increase by at least 27 per block.

Let \(L=m_0+10\) and \(U=5p+(2p+1)r+1\). Set the nominal relative slots as follows.

| Original block | Order | Nominal relative slot |
| --- | --- | --- |
| Vertex \(v\) | All three | \(Lv\) |
| Singleton edge \(e\) | 3 | \(L(3p+(2p+1)e)\) |
| Singleton dummy \(\delta\) | 1 and 2 | \(L(U+(p+1)\delta)\) |

Each order's relative slots strictly increase in its original block order. Dividing by \(L\), the sums of nominal relative slots for the intended pair at vertex \(v\), edge \(e=uv\), and dummy \(\delta=\delta(v,h)\) are respectively
\[
3v,\qquad 3p+(2p+1)e+u+v,\qquad 2U+2(p+1)\delta+v.
\]
The first family is increasing up to \(3p\). The second family lies strictly between \(3p\) and \(U\). Its values increase with \(e\) because \(2\le u+v\le2p\). The third family lies above \(U\) and increases with \(\delta\). Thus the only two original methods with equal nominal relative-slot sums are \(a_v,b_v\) at the same vertex.

Take \(H\) to be the largest nominal relative slot plus 3 and \(T=7H\). Add \(6H\) to all slots in order 3. We allow certain original blocks to move by 0, 1 or 2 slots to the right. As nominal slots within each order are at least \(L>2\) apart, these shifts preserve each order's layout. After shifting, the relative slots all lie in \([0,H-1]\). Therefore \(C_j=2m_0\) for \(H\le j<6H\), since all original methods in orders 1 and 2 precede those spacer blocks, and all original methods in order 3 follow them.

## Choice of shifts and proof of stability

Every original summed rank lies between \(54H+3\) and \(81H-27+3m_0\). For \(j<H\) the spacer score is at most \(27H-12+3m_0\). For \(j\ge6H\) it is at least \(162H+15\). These two ranges are more than three units away from every original summed rank because \(H\ge m_0+10\).

For the spacer blocks between these ranges, choose shifts so each original summed rank has residue from 9 to 18 inclusive modulo 27 relative to \(15+2m_0\). A movable block adds 0, 9 or 18 to an original method's summed rank in the moved order. Exactly one of these choices places its residue in \([9,17]\).

First shift the vertex blocks in order 1, using \(a_v\) for the residue calculation. Each \(b_v\) has summed rank exactly one larger, since each original pair stays inside the same vertex block in all three orders. Its residue is therefore in \([10,18]\). Then shift each singleton edge comparator in order 3 and each singleton dummy in order 1, using its own current summed rank. Each singleton shift changes only that original method's summed rank. Every original score is now at least nine units away from the spacer scores with \(H\le j<6H\).

Two original methods outside the same intended pair have nominal relative-slot sums differing by at least \(L\). Their summed ranks differ in absolute value by at least \(9L-3m_0-54>3\) after accounting for their original scores and all shifts. Spacer methods in the same block tie and those in different blocks differ by at least 27.

Every pair other than the intended pairs is either tied or has a summed lead of at least four in its eligible direction. A single withdrawal changes a surviving summed lead by at most three, because it changes each per-order rank gap by at most one. Thus every unintended eligible direction survives one withdrawal. The spacer insertion leaves each original vertex block intact, so it preserves all intended leads and their harmful singletons. No spacer appears between the endpoints of an intended pair in any order.

## Reduction

The conflict graph on all eligible directions consists of the input cubic graph on the intended directions and isolated vertices for the stable directions. With \(T\) spacer blocks, the number of stable directions is
\[
81\binom{T}{2}+9Tm_0+\binom{m_0}{2}-p.
\]
The three terms count spacer pairs from distinct blocks, spacer–original pairs and original pairs outside the intended pairs. Each such unordered pair contributes exactly one eligible direction. Asking for a list of this many stable directions plus \(k\) is equivalent to asking for an independent set of size \(k\) in the cubic graph. The number of spacer blocks is \(T=O(p^3)\), so the strict orders can be written explicitly in polynomial time.

The construction uses ties after a withdrawal as losses. The full-roster ties inside each spacer block are equal summed ranks from strict case orders.

## Verification

Run `python3 -B verify_full_eligible.py` from this directory with Python 3.10 or later. The script checks all 64 edge orientations of the complete graph on four vertices and 16 distinct orientations each for the complete bipartite graph \(K_{3,3}\), the cube and the Petersen graph. It verifies each original summed rank against its nearest spacer scores, checks all original-method comparison gaps and recovers every harmful singleton and conflict edge. The spacer score formulas represent all spacer blocks without materializing their identical structure.

It also directly reranks one expanded orientation of the complete graph on four vertices to cross-check the spacer and original rank formulas.

## Strict reversals

The strict version repeats the original three orders seven times and adds three orders sorting the original rank-sum classes, preserving ties in total within each spacer block. For each intended pair orient the order against its lead twice and with it once. Its new gap is 6/24, and an incident-edge removal gives -1/24. Other eligible comparisons survive all single deletions as shown in the manuscript. Run python3 full_list/verify_strict_full.py from the root.
