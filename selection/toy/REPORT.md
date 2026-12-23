# Equal-weight coverage and held-out failure

Fix two metrics, a qualification threshold of 1/4 in average rank lead, and a budget of one failure across readers. A release copies one incumbent at every case and metric, preserving the ties with that incumbent. The training graph has one vertex for every direction qualifying somewhere on the full simplex. It joins two directions when the same copy can overturn both, with separate weights allowed. We maximize list length first and then maximize the number of initially qualified equal-weight directions that survive the worst training release. The probabilities below use uniform choice from the indicated family of optimum lists for a fixed held-out profile.

## Three incumbents and two cases

The incumbent rank and the strict held-out order, best to worst, are shown below. X is the new entrant.

| Metric | Case | Incumbent order | Held-out order |
| --- | --- | --- | --- |
| 1 | 1 | C A B | C X A B |
| 1 | 2 | A C B | A C X B |
| 2 | 1 | A B C | A B X C |
| 2 | 2 | B A C | B X A C |

Write AB for the direction A above B and let t be the weight on metric 1. If D is the vector of pre-insertion summed leads over cases, qualification means (t, 1-t) dot (4D - 2) >= 0. The new summed lead must be strictly positive for the direction to survive. These are all four qualifying directions.

| Direction | Qualification vector | Copy A post lead | Copy B post lead | Copy C post lead | Held-out post lead |
| --- | --- | --- | --- | --- | --- |
| AB | (10, -2) | (5, 1) | (3, -1) | (4, 0) | (4, -1) |
| AC | (-2, 10) | (1, 5) | (0, 4) | (-1, 3) | (-1, 4) |
| BC | (-14, 10) | (-4, 4) | (-3, 5) | (-5, 3) | (-5, 5) |
| CB | (10, -14) | (4, -4) | (3, -5) | (5, -3) | (5, -5) |

Copy A gives no edge, copy B gives AB-CB, and copy C gives AC-BC. The graph consists of two disjoint edges. Each longest list takes one endpoint of each. AB and AC qualify at equal weights and survive all copies. The held-out release induces only AB-AC. It strictly overturns AB for t in (1/6, 1/5) and AC for t in (4/5, 5/6). One fixed release therefore gives two failures at different interior readers.

| Longest list | Worst surviving equal-weight coverage | Held-out violation |
| --- | ---: | --- |
| AB, AC | 2 | Yes |
| AB, BC | 1 | No |
| AC, CB | 1 | No |
| BC, CB | 0 | No |

The violation fraction rises from 1/4 to 1. Among all 256 strict insertion profiles on this fixed board, nine produce that increase and the other 247 produce zero violations in both families. The 256 profiles are enumerated to describe this board, with no assumption about a distribution of future releases.

## Minimal dimensions and the loss deduction

With 3 incumbents and 1 case, all 36 pairs of strict metric rankings and all 16 strict insertions per pair were evaluated. Across these 576 board-release pairs the violation fraction never increases, including the weak boundaries in eligibility and failure. The certificate also gives a 4-incumbent, 1-case example with a rise from 1/4 to 1. The dimensions (3, 2) and (4, 1) are both minimal under coordinatewise comparison among the requested 3-6 incumbents.

In the 3-incumbent, 4-case example, four lists share maximum length three. Each has exactly one direction qualified at equal weights. The two lists containing CB lose CB when the entrant copies B. At equal weights CB has qualification slack 2 in the scaled vector and post lead -1/2. Both lists containing AB instead retain their one qualified comparison under every copy. The held-out graph has only the edge AB-AC. Both selected lists contain that edge, so the violation fraction rises from 2/4 to 2/2. Maximizing the raw equal-weight qualification count gives the original 2/4. This example isolates the effect of deducting the possible loss and gives two distinct secondary optima.

The verifier reranks each release directly with competition ranks and uses rational sign intervals to compare weak and strict edge sets. Every edge in each reported training or held-out graph has a witness with strictly positive qualification slack and a strictly negative post lead at interior weights, and all equal-weight qualification and survival decisions used by the secondary objective have nonzero slack. The graph estimates a guarantee for the specified copying library. The held-out order can combine placements that produce a pair of losses absent from that library.

Run `python3 -B verify.py --output replay-certificate.json` from this directory to regenerate the certificate. The certificate records ranks, insertion positions, the complete direction and edge sets, rational witnesses, and every longest list in each example.
