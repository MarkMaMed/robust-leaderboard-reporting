# All edges and nonedges in the pooled shared-position graphs

This check is separate from verifying the selected lists and their upper bounds. For each of 12 views and two weight domains it recovers the complete graph under entry alone and under entry with up to one exit. It matches every witnessed integral edge and independently excludes shared fractional feasibility for every other pair. No information about separately optimized placements is needed.

From the extracted root with NumPy and the archived raw performance CSVs:

    python3 full_graph/complete.py --inputs replay-full/inputs --output rechecked-graphs.csv --workers 2
    cmp full_graph/summary.csv rechecked-graphs.csv

The helper functions in entrant_certificate/check.py operate on the raw ranks. Each graph has one vertex per eligible direction. A witness for an edge specifies integer weights, an optional departure and integer entrant effects on the joint frontier. If a withdrawal already suffices the added row can be placed last. Every fractional nonedge test checks qualification and individual losses first. If necessary it verifies a nonnegative integer combination of five weight inequalities which is strictly negative on every generating vertex. This proves no feasible shared fractional entrant and hence no integral entrant. The combined policy reuses each relevant no-exit exclusion proved for entry alone.

The 48 graphs cover 283,176 direction pairs. Of these, 82,136 have integral witnesses. For the 201,040 remaining pairs, 96,872 no-exit exclusions are reused. Across distinct roster and pair contexts 660,339 fail a single-direction screen and 418,636 have integer separators. Totals sum across views, domains and policies. They are not distinct scientific observations.

To rebuild the integer multipliers, use SciPy with --build and --proofs pointing to a new directory. The build step only proposes values and checks them with integer arithmetic. The default replay requires no numerical optimization.
