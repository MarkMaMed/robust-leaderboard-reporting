# Coupled insertion cuts for two readers

This note analyzes the identical-order, two-criterion construction with an added constraint on a single entrant. At most K cases can use different insertion cuts in the two criteria. There is one entrant, no withdrawal, and no restriction on cuts beyond this coupling. Reader weights range between the two endpoints whose first coordinates are (1−ρ)/2 and (1+ρ)/2. Any subset containing the two endpoints yields the same result. A direction initially qualifies at a lead of at least 1/4.

Let d≥2, let r be a positive multiple of d, and write b=2d−1 and h=min(b, floor(K/2)). The construction has 2r methods and n=8d−2 cases. Its largest per-reader report with at most one loss has length r for every K. Its largest across-reader report has length r when ρh<1 and length 1 when ρh≥1. For strict reversals the boundary ρh=1 instead has across-reader length r.

## Orders and per-reader length

Use methods A_i and B_i for i=1 through r. Use 2b cases of B_i A_i blocks and 2b cases of A_i B_i blocks. For each block type, walk the indices in increasing order on b cases and decreasing order on b cases. In two additional cases, partition consecutive indices into batches of size d and list a batch's A methods before its B methods. Visit the indices in opposite orders in these two cases, also reversing the batch order. Both criteria use exactly the same incumbent orders.

Within each criterion all A methods have the same summed rank and all B methods have the same summed rank. Their summed difference is 2d, so precisely the r² directions A_i over B_j qualify. Call the direction with i=j a diagonal. Only B_i A_i cases can hurt a diagonal, and a single cut in one column hurts at most one diagonal in a case. At any common weighting, the total decrease of two diagonals is therefore at most 2b<4d. The r diagonals form a feasible report. Conversely, putting the entrant immediately before a shared winner A_i in every case and both columns decreases any two directions from that winner by at least 2b>2d, independently of the weights. Thus a feasible report uses at most one direction per A method.

## Across-reader length

Consider any two diagonals. Normalize their cuts by replacing any individual cut that hurts neither with a cut giving one of them a decrease of one on each B_i A_i case. When both cuts were the same and ineffective, choose a common replacement. Already differing cuts consume at most one unit of the budget on that case. On noncontributing cases use a common last-place cut, which can only increase the two decreases. After normalization one of the two directions receives the unit decrease in each column on each of the 2b contributing cases.

Let the first direction receive u and v of the 2b decreases in the two columns, with u≥v after interchanging the columns if needed. Then t=u−v≤min(K, 2b). Weight each direction by its own favorable endpoint. The smaller of its best decreases and the other's best decrease equals

    b + (ρ t − |u + v − 2b|) / 2.

The parity of u+v is the parity of t. For even t this expression is at most b+ρ floor(t/2). For odd t it is at most b+ρ floor(t/2)+(ρ−1)/2, which is also at most b+ρ floor(t/2). Thus the smaller decrease is at most b+ρh, and the two diagonals cannot both lose when it is below the original lead of b+1. For strict reversals, equality also leaves the two diagonals safe.

To show that every pair conflicts in the other regime, give each direction a private column with weight p=(1+ρ)/2 for its own reader. Write q=1−p for its weight on the other column. Insert last whenever no other cut is specified.

- **Two diagonals, or two non-diagonals with the same index orientation.** The directions have 2b cases on which cuts can reduce each separately by one and neither cut increases the other lead. For diagonals, these are all B_i A_i cases and the cuts fall within the targeted blocks. For non-diagonals, use both block types in the index order where their B endpoints precede their A endpoints, cutting between blocks. On 2h of these cases use different cuts across the columns, giving each direction a decrease of one on its private column. Of the remaining cases assign b−h shared cuts to each direction. Both weighted decreases are at least b+ρh.
- **Oppositely oriented non-diagonals with different index intervals.** One of the intervals contains a gap between adjacent indices that is absent from the other. The direction with an exclusive gap uses that gap on both columns of its 2b favorable cases, leaving the other direction unaffected. The other direction has the opposite favorable index order. In these 2b cases it uses b−h common cuts and 2h cuts only on its private column. It decreases by b−h+2hp. Even if every one of these cuts hurts the first direction's objective by increasing its lead, the first direction's net decrease is at least 2b−(b−h)−2hq. These bounds both equal b+ρh.
- **Oppositely oriented non-diagonals with the same index interval.** Their indices are swapped. In all B_i A_i cases choose a common cut inside an endpoint block to hurt only the favored direction. This gives each direction b. On the A_i B_i cases assign h favorable cases to each direction, using a cut only in its private column and putting the entrant last in the other. Each direction gains at least hp and loses at most hq. This uses 2h differing cases in total.
- **One diagonal and one non-diagonal.** The non-diagonal gets b shared decreases on its favorable A_i B_i cases. Initially give the diagonal a shared decrease on every B_i A_i case. If the diagonal's index is strictly inside the non-diagonal's index interval, the B_i A_i cuts add b and subtract b for the non-diagonal depending on the index order, leaving it at b. Modify cuts in the unfavorable cases by inserting last. If the diagonal's index is outside the interval, the initial B_i A_i cuts leave the non-diagonal at b. Modify cuts in the favorable cases to cut between the non-diagonal's endpoint blocks. In either case each modified column trades one unit of decrease from the diagonal to the non-diagonal. Use nested modified sets of sizes (b−1)/2 and (b+1)/2 in the two columns, so just one case differs. Both directions can achieve weighted decrease (3b+ρ)/2>b+1 by favoring the column where it receives the larger decrease. If the diagonal index is an endpoint of the interval, the initial shared cuts already give each direction a decrease of 2b.

Thus every pair is incompatible when b+ρh reaches the threshold for the specified loss convention. Independently, below the threshold the diagonals give the across-reader optimum of r, since the per-reader upper bound also applies to the across-reader rule.

## Replay

Use Python 3.9 or later. Run without optimized assertions.

```bash
python3 -B verify.py --verify certificate.json
python3 -B verify.py --output regenerated.json
```

The verifier constructs the rows independently and re-ranks after inserting at each possible cut in each column. For a given pair and two choices of readers, it accumulates the two integer-scaled lead changes and the number of cases with different cuts. A state is discarded only when another provides at least as much decrease on both directions with no more differing cases. Affine dependence of lead on weight makes the endpoints sufficient for the across-reader test. Exchanging the two identical columns leaves two distinct configurations to enumerate, same-side readers and opposite-side readers. The script independently checks the per-reader r bound by two-diagonal combined decreases and the shared-winner conflict. The certificate gives the minimum number of different cases needed for weak and strict failure for each pair. A null value indicates impossibility even with all cases allowed to differ.

For d=3, r=6, and ρ=1/4, all 630 pairs are weakly incompatible at K=8, with 564 strictly incompatible pairs and no strict diagonal conflicts. At K=10 all 630 pairs are strictly incompatible. The verifier also checks the same transition with r=3, and the endpoint equality cases (d,r,ρ)=(2,4,1/3) and (3,3,1/5).
