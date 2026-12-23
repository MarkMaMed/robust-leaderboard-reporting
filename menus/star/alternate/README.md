# Two criteria separate the reader rules at every loss budget

For every integer \(r\ge2\), there is a table with \(3r+1\) methods, two criteria, and \(80r\) equally weighted strict cases. The original qualification threshold is \(1/4\). No method leaves. A single new method may be required to have the same integer insertion cut on both criteria in each case.

The longest report with at most one loss per reader has length \(L=r\). The longest report with at most \(k\) losses across readers has length \(A_k=\min(k,r)\). Both optimize over all eligible directions. The claim holds on the full simplex, on the near-equal interval \([3/8,5/8]\) for the weight on criterion one, and on the \(r\)-point menu specified below. The same insertion witnesses strict reversal with strict qualification on every direction at its own weight.

## Equally weighted cases

The methods are \(A_1,\ldots,A_r\), \(C_1,\ldots,C_{2r}\), and the singleton \(B\). Within each case choose one order of the three groups. Each copy of a letter denotes its full group, and the leftmost group ranks first.

| Group order | Criterion 1 | Criterion 2 |
| --- | ---: | ---: |
| BCA | \(20r+1\) | \(20r+1\) |
| ABC | \(30r-9\) | \(30r-9\) |
| ACB | \(10r+4\) | \(10r-1\) |
| CAB | \(20r+4\) | \(20r+9\) |

In each column list the cases in the given order of group types. Use increasing \(A\) indices on the first \(40r+1\) cases and decreasing indices on the rest. Use increasing \(C\) indices on the first \(40r\) cases and decreasing indices on the rest. Both columns use identical within-group orders in each case. As paired rows they differ on five cases, all with types ACB and CAB and with \(B\) ranked last in both columns. Thus \(B\) has the same rank on both criteria in every case. Each criterion has six distinct orders, and the paired table has seven distinct case types if identical cases are combined with their multiplicities.

For an ordered comparison, lead is loser rank minus winner rank. Write \(n=80r\), and let \(P,Q,X\) denote the count of BCA, the combined count of BCA and ABC, and the value satisfying \(\#\mathrm{ACB}=X-Q+P\), respectively. The mean lead of the center of \(A\) over \(B\) has numerator

\[
 nF=(r+1)(n/2-P)+2r(X-Q).
\]

The unbiased \(C\) ranks all coincide at the center of their group on average. Their lead over \(B\) satisfies

\[
 2nG=(3r+1)(3n/2-P-2Q)-nF.
\]

The counts give \(P=20r+1\), \(Q=50r-8\), and \(X=40r-5\) or \(40r-10\). Substituting gives \(nF=25r-1\) or \(15r-1\) and \(G=1/8+1/(10r)\) or \(3/16+1/(10r)\), respectively. The excess ascending \(A\) cases raises the mean rank of \(A_i\) above its group center by \((2i-r-1)/n\), with the sign reversed for low indices. Therefore the lead of \(A_i\) over \(B\) at first-coordinate weight \(w\) is

\[
 F_i(w)=\tfrac14+\tfrac18(w-\tfrac12)-\frac{2i-r}{80r}.
\]

The old \(C\)-over-\(B\) leads are positive and strictly below \(1/4\). The largest \(A\)-over-\(C\) lead is \(1/5-1/(8r)\) and the largest \(C\)-over-\(A\) lead is \((r+8)/(80r)\le1/16\). Within \(A\) the absolute difference of mean ranks is less than \(1/40\). Within \(C\) it is zero. The old \(A\)-over-\(B\) leads stay positive at both weight extremes. The bounds extend to their mixtures by affinity. Each \(A_i\)-over-\(B\) direction qualifies near equal weights as shown below. Thus precisely these \(r\) directions are eligible.

## Exact report lengths

With a strict order a single insertion can reduce \(A_i\)'s lead over \(B\) only if \(B\) ranked earlier than \(A_i\). This occurs in BCA and in no other case. The maximal decrease is consequently \(p=P/n=1/4+1/(80r)\), in either column and at any mixture. The same upper bound holds if a tied entrant is interpreted with competition ranks, since the incumbent shifts then equal those of a cut immediately after the tied incumbent.

An eligible direction can lose only if \(1/4\le F_i(w)\le p\). The resulting intervals have left endpoints

\[
 \ell_i=\tfrac12+\frac{2i-r}{10r}
\]

and width \(1/(10r)\). The left endpoints are \(1/(5r)\) apart. Thus one weighting never has two qualified losses, regardless of where the entrant is inserted. Reporting all eligible directions gives \(L=r\).

Now insert the same entrant immediately after \(B\) in every case and column. Because \(B\)'s original rank agrees between columns, the two cuts agree case by case. This insertion attains \(p\) simultaneously on all \(r\) directions. For direction \(i\) use the midpoint \(w_i=\ell_i+1/(20r)\) of its interval. Every midpoint belongs to \([3/8,5/8]\), including the right endpoint for \(r=2\). The original lead is \(1/4+1/(160r)\), and the new lead is \(-1/(160r)\). Thus all directions can fail across readers under one update. A report of size greater than \(k\) is impossible across readers, and any report of size at most \(k\) meets that loss budget. This proves \(A_k=\min(k,r)\).

## A shorter equal-weight table

Use \(n=64r\) and the following counts. Keep the same rule for ordering within groups, with \(A\) ascending on the first \(n/2+1\) rows and \(C\) ascending on the first \(n/2\) rows.

| Group order | Criterion 1 | Criterion 2 |
| --- | ---: | ---: |
| BCA | \(16r+1\) | \(16r+1\) |
| ABC | \(24r-7\) | \(24r-7\) |
| ACB | \(8r+4\) | \(8r-1\) |
| CAB | \(16r+2\) | \(16r+7\) |

Here \(F_i(w)=1/4+(5/32)(w-1/2)-(2i-r)/(64r)\), and \(p=1/4+1/(64r)\). The \(C\)-over-\(B\) leads are \(3/32+3/(32r)\) and \(11/64+3/(32r)\), both below \(1/4\). The maximal \(A\)-over-\(C\) lead is \(1/4-1/(8r)\). The \(C\)-over-\(A\) leads are below \(1/4\) because all \(A\)-over-\(B\) leads are positive and all \(C\)-over-\(B\) leads are below \(1/4\). The within-group differences are at most \(1/32\). The same directions are eligible, the weight windows are identical, and both strict margins are \(1/(128r)\). The construction still uses five differing paired orders and no differing entry cuts.

## Finite weight menus

For any two-criterion table and any ordered menu of \(h\) weights, fix a largest per-reader one-loss report. Every direction's nonempty qualification set is an initial or final segment of the menu. The post-update lead is affine in \(w\), so a qualifying loss anywhere on a segment implies a loss at one of that segment's endpoints. Within the report a fixed update has at most one loss per weight.

For \(k=2\), take the largest of the at most \(2h-1\) classes with identical qualification segments. Its losses are controlled by two endpoints. For \(3\le k\le h\), group the \(h-2\) interior indices into sets of size at most \(k-2\). Assign each qualifying direction whose segment has an interior endpoint to the group containing that endpoint. Assign the full segment and the endpoint singletons to any group. Each group has at most \(k\) distinct possible witness weights, consisting of its interior indices and the menu extremes. Take the largest group. This gives \(L/A_k\le\max(1,\lceil(h-2)/(k-2)\rceil)\) for \(k\ge3\), and \(L/A_2\le2h-1\). Both are at most \(4h/k\).

For the lower bound take \(r=h\) and the \(h\) distinct interval midpoints in the construction. Then \(L/A_k=h/k\) for \(2\le k\le h\). Hence the worst-case ratio is \(\Theta(h/k)\) with constants uniform in that range. The upper bound uses only affinity and the stated per-reader budget.

## Witness margins and replay

Earlier constructions for bounded values of \(k\) use margins independent of \(r\). This construction gives every \(k\) and exact list lengths with the same entry cuts across criteria. Both witness margins above \(1/4\) and below zero are proportional to \(1/r\). Neither construction here gives a constant-margin result as \(r\) grows.

Run from this directory with Python 3.9 or newer and assertions enabled.

```bash
python3 -B verify.py --verify certificate.json
python3 -B verify.py --output regenerated.json
```

The script builds both tables, enumerates all directed comparisons, computes maximum single-cut decreases directly on each distinct row, and reranks after the common-cut entry. It checks all 106 strictly qualifying reversal witnesses on 12 instances. The certificate records the exact endpoints, midpoint weights, and old and new leads.
