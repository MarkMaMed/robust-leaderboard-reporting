# Fixed margins in the two-reader problem

A single entrant changes the mean rank gap of a direction by at most one in either criterion. There is no withdrawal. Write \(F_i(w)\) for the original mean lead and \(G_i(w)\) for the updated lead. The ordinary rule calls a direction lost at a reader when \(F_i\ge\tau\) and \(G_i\le0\). A margin-\(\eta\) loss requires \(F_i\ge\tau+\eta\) and \(G_i\le-\eta\).

The two meanings of fixed margins lead to different results. If only the across-reader witnesses must have margin \(\eta\) while the per-reader guarantee still uses the ordinary rule, the argument below bounds any star with no eligible comparisons among its leaves. It does not settle unrestricted candidate sets for \(k\ge8\). If both policies count only margin-\(\eta\) losses, there is an exact unbounded construction for any \(k\), even with identical entry cuts on both columns.

## General mesh bound for stronger witnesses

For this bound the eligible vertex set is the same under both policies and uses ordinary qualification. Only the definition of a counted loss uses the positive margin on the across-reader side. Restricting eligibility to the higher threshold could exclude all claims and invalidate the ratio. We assume a nonempty ordinary eligible set.

Normalize the reader interval to \([0,1]\), and suppose all relevant original and updated leads have slopes of absolute value at most \(B\). A margin-\(\eta\) loss is an ordinary loss at the nearest point of the uniform grid with

\[
 h=\max(2,1+\lceil B/(2\eta)\rceil)
\]

points. The nearest-point error is at most \(1/(2(h-1))\). If the original reader set is a smaller finite menu, the interval version of this statement does not treat grid points outside the menu as possible readers.

Consider a longest ordinary one-loss per-reader report, of length \(L\). On the grid every selected direction's qualification set is a nonempty prefix or suffix, since the grid includes both reader endpoints. If a direction is lost at one grid weight under a given update, the affine updated lead also fails at one endpoint of its qualifying grid segment. For \(k=2\), divide the \(L\) directions according to at most \(2h-1\) distinct qualification segments, each with two endpoints. For \(3\le k\le h\), partition the \(h-2\) interior grid endpoints into sets of size at most \(k-2\). Group together the qualifying segments whose interior endpoint is in the same set. Assign the full segment and the endpoint singletons to any group. Each group has at most \(k\) possible witness weights. The largest group therefore allows at most \(k\) margin-\(\eta\) losses across readers under any update. With \(A_{k,\eta}\) the optimum under that across-reader rule, this gives

\[
 \frac L{A_{2,\eta}}\le2h-1,\qquad
 \frac L{A_{k,\eta}}\le\max\{1,\lceil(h-2)/(k-2)\rceil\}\quad(3\le k\le h).
\]

For \(k\ge h\) the whole ordinary report satisfies the stronger across-reader rule. The same reasoning applies to two positive loss margins if the across-reader margin exceeds the per-reader margin by \(\eta\). It does not compare the two policies at the same positive margin by continuity alone.

For \(m\) original methods and a reader interval of width \(\rho\) in the first-coordinate weight, one can use \(B=2\rho m\). This bound does not depend on the number of cases. If the two paired original orders differ in only \(q\) of \(n\) cases, the old slope is at most \(2\rho(m-1)q/n\). With identical entry cuts the updated slope is at most \(2\rho m q/n\), since cases with identical original orders still agree. With unrestricted cuts, one can instead use \(2\rho(m-1)q/n+2\rho\) for the updated slope. Thus a bounded value of \(mq/n\) limits the ordinary versus stronger-witness separation at fixed \(\eta\), even when \(m\) grows.

## Obstruction for an isolated star

Take a report of directions \(A_i\) over the same method \(B\), and assume it obeys the ordinary per-reader budget of one. Suppose no direction between any two leaves \(A_i,A_j\) is eligible on the whole reader interval. Equivalently for this argument, assume the original star leads satisfy \(|F_i(w)-F_j(w)|\le\tau\) on that interval. The following bound applies to the number of its directions that can have margin-\(\eta\) loss at any reader under any update:

\[
 N\le\frac{2+3\tau}{2\eta}.
\]

Indeed, placing the entrant immediately after \(B\) in every case and column attains the largest possible decrease of every star direction. With strict original rows, the decrease on a case is one if \(B\) precedes \(A_i\), and zero otherwise. For each direction the weighted maximal decrease is an affine function with values in \([0,1]\), hence slope at most one in absolute value after normalizing the reader interval to \([0,1]\). All \(N\) strong losses can therefore be witnessed under this one update.

Let a reference original lead \(F_0\) have slope of absolute value \(S\). The other original slopes have absolute values at most \(S+2\tau\), and the updated slopes under the copying update have absolute values at most \(S+2\tau+1\). Each strong loss witness \(w_i\) satisfies \(\tau+\eta\le F_i(w_i)\le1-\eta\). Hence \(F_0(w_i)\in[\eta,1+\tau-\eta]\). The span of all witness weights is at most \(\min(1,(1+\tau-2\eta)/S)\) for \(S>0\), and at most one for \(S=0\).

Two different witnesses closer than or equal to \(2\eta/(S+2\tau+1)\) have a midpoint at which both directions exhibit ordinary losses under the same entry. This contradicts the common-reader budget. Packing the witness weights on their span yields

\[
 N\le 1+\frac{S+2\tau+1}{2\eta}\min\{1,(1+\tau-2\eta)/S\}
 \le \frac{2+3\tau}{2\eta}.
\]

Use the continuous value one for the minimum when \(S=0\). In the case \(\tau=1/4\) the bound is \(11/(8\eta)\). The same proof applies to a shared winner by putting the entrant immediately before it. Those cuts need only be allowed by the entry model. This rules out an arbitrarily long robustly breakable isolated star under the ordinary one-loss guarantee. Large old slopes alone cannot avoid the obstruction, since the witness weights then occupy a comparably small interval. The argument does not cover a construction with additional eligible directions between leaves.

The \(64r\)-case isolated-star example from the companion note gives a lower bound of \(r/\min(k,r)\) for this comparison of rules whenever \(\eta\le1/(128r)\). Consequently the margin-dependent separation is at least of order \(1/(\eta k)\) when \(\eta k\) is small. This lower bound remains finite at fixed \(\eta\).

## Exact example when both rules count stronger losses

Fix \(\tau=1/4\) and \(\eta=1/100\). For each integer \(r\ge2\), use \(3r+1\) methods in groups \(A\) of size \(r\), \(C\) of size \(2r\), and the singleton \(B\). Use the following numbers of equally weighted cases in the indicated group order.

| Group order | Criterion 1 | Criterion 2 |
| --- | ---: | ---: |
| BCA | \(108r+5\) | \(108r+5\) |
| ABC | \(138r-45\) | \(138r-45\) |
| ACB | \(62r+26\) | \(62r+1\) |
| CAB | \(92r+14\) | \(92r+39\) |

The cases are listed in this group-order sequence in both columns. Use ascending \(A\) on the first \(200r+5\) cases and descending \(A\) on the rest. Use ascending \(C\) on the first \(200r\) cases and descending \(C\) on the rest. The two criteria use the same within-group orders on each case. They differ on 25 cases, switching between ACB and CAB, so the rank of \(B\) agrees on both columns everywhere.

The original lead on direction \(i\) from \(A_i\) to \(B\), and the maximal possible decrease of that lead at any weighting, are

\[
 F_i(w)=\tfrac14+\eta+\tfrac18(w-\tfrac12)-\frac{2i-r}{80r},
 \qquad
 p=\tfrac14+2\eta+\frac1{80r}.
\]

The \(C\)-over-\(B\) leads are \(1/8-\eta/2+1/(10r)\) and \(3/16-\eta/2+1/(10r)\), both below \(1/4\). The largest possible absolute \(A\)-to-\(C\) gap stays below \(1/4\), as do the within-group differences. No other direction qualifies.

A margin-\(\eta\) loss can occur only on the narrow interval \(1/4+\eta\le F_i(w)\le p-\eta\). Its left endpoint is \(1/2+(2i-r)/(10r)\), its width is \(1/(10r)\), and the left endpoints are \(1/(5r)\) apart. Both policies therefore consider \(r\) eligible directions, and the stronger per-reader optimum is \(r\). Putting the entrant immediately after \(B\) in every row realizes \(p\) simultaneously, using the same cut in both columns. At the midpoint of each interval the old and updated leads are \(1/4+\eta+1/(160r)\) and \(-\eta-1/(160r)\), respectively. All midpoints belong to the near-equal interval. Thus the stronger across-reader optimum is exactly \(\min(k,r)\).

Under the ordinary rule the same example has much wider loss intervals. They are centered at the same weights, but have width \(16\eta+1/(10r)\). The common-copy update attains every interval, so a report with ordinary one-loss protection can only use disjoint intervals. Their centers are \(1/(5r)\) apart. Each successive selected index must differ by at least \(\lfloor80\eta r+1/2\rfloor+1\), so the ordinary per-reader optimum is at most two. This explains why the construction does not extend the stronger-margin witnesses of the ordinary-rule theorem.

## Status

For the ordinary per-reader guarantee with fixed positive margins required of its across-reader failure witnesses, the unrestricted two-criterion full-list question for \(k\ge8\) remains open in this note. The mesh bound depends on slopes, and the isolated-star bound does not apply to additional directions between leaves. The finite equal-case construction above instead resolves the separate interpretation in which both policies use the same stronger failure test.

Run the independent integer and rational replay from this directory.

```bash
python3 -B verify.py --verify certificate.json
```
