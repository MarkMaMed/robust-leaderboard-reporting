# Integer verification of the paired star construction

For each integer r at least 2, the construction has 3r+1 methods and 80r equally weighted cases. Seven paired strict-order types suffice to represent the cases with integer multiplicities. The criteria use the same order within their A block and within their C block on each case. The two complete criterion orders differ in exactly five cases. The B position agrees on every case, so strictly inserting the entrant immediately after B uses the same rank in the two criteria on each case.

| Directed comparison | First criterion summed lead | Second criterion summed lead |
|---|---:|---:|
| A_i over B | 26r−2i | 16r−2i |
| C over B | 10r+8 | 15r+8 |

The exact quarter-rank qualification threshold in summed rank units is 20r. The verifier enumerates every directed comparison and checks that the only ones that can qualify anywhere on the full simplex are the r comparisons from A to B. Each such comparison qualifies within the near-equal interval as well.

For each A_i over B, the verifier enumerates all strict entrant ranks in each compressed case. The decrease can be positive only when B precedes A_i, which happens in 20r+1 cases in each criterion. The largest possible summed decrease is therefore 20r+1 for each criterion, and the shared entrant placed immediately after B attains that maximum for every A_i in both criteria.

At first-criterion weight w, the old summed lead is 16r−2i+10rw. Qualification and a nonpositive post-entry lead can occur together only on the closed window

~~~text
[2/5+i/(5r), 2/5+i/(5r)+1/(10r)].
~~~

Each window has width 1/(10r) and its left endpoint is 1/(5r) from the next. They are disjoint, proving at most one loss for any reader and entrant. Every window midpoint is in [3/8,5/8] and yields strict original qualification and a strictly reversed post-entry lead for the same entrant. The full last window extends beyond 5/8 for r=2 and r=3, while its midpoint remains admissible. Under an across-reader budget of k losses, the maximum feasible list length equals min(k,r) because this one entrant realizes every listed failure at its witness weight.

## Offline checks

Run these commands from the project root.

~~~sh
python3 -B menus/star/verify.py
python3 -B menus/star/test_verify.py
~~~

The default run verified r=2, 3, 4, 9, and 32. A separate run verified every integer r from 2 through 40. Four tests compared the compressed representation with direct case-by-case construction, tested the small-r boundary, and rejected invalid inputs and a modified order.

