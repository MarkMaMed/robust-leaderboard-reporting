# Tighter upper bounds from additional shared releases

This extension keeps the independently certified lower lists and adds more witnessed release constraints. It tightens the different budget levels as follows.

| Loss budget | Lower bound | Upper bound after the first search | Upper bound after the additional search |
| --- | ---: | ---: | ---: |
| 1 | 365 | 365 | 365 |
| 2 | 478 | 836 | 775 |
| 3 | 569 | 1,097 | 1,001 |

The additional search uses 1,963 new jointly losing groups. The final cover certificates directly verify 984 shared releases from the public ranks. The new upper bounds still leave a considerable gap. The search uses a subset of realizable scenarios and a fractional cover.

Starting from the groups used in the first search's certificates, solve the reporting linear program with a variable in [0,1] per claim. Its capacity constraints use only groups whose common release is witnessed. Use the relaxed claim weights to prioritize promising candidate weight-and-withdrawal scenarios. Candidate weights come from a denominator-seven simplex grid, the equal point and the archived pair-witness weights of modest integer size. For each candidate, screen claims by eligibility and individually strongest attainable loss. To propose one shared entrant, weight those claims by the relaxed selection values and the room available at their individually strongest loss, then choose each cell's legal cut to minimize their weighted sum of new gaps. Evaluate the complete shared release using integer weights and exact ranks. If a new group violates the current relaxed solution, add its capacity inequality. Run two passes through both budget levels and recalculate the fractional covers, then round and repair them as in the first search.

The relaxed numerical solution and the proposed cuts guide the search. The upper proof requires only explicit entrant cuts, exact original and final gap checks and integer cover coefficients. It does not use the relaxed solution to certify an inequality.

From the anonymous artifact root, verify the tighter frozen bounds without running either search:

    python3 -B budget/run.py --bundle . --inputs replay-full/inputs \
        --output budget/enriched --verify

To regenerate the additional search with SciPy installed:

    python3 -B budget/enrich.py --bundle . --inputs replay-full/inputs \
        --frozen budget/output --output replay-budget-enriched

The additional search ran in under one minute on the audit server. See README.md for the definitions, the lower certificates and the upstream rank inputs.

