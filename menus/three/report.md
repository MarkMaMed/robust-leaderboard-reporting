# Finite-menu construction verification

The verification rebuilds the original strict ranks from compressed integer case blocks. It checks the summed lead on every ordered comparison under each finite-menu reader, then inserts an integer-scored entrant immediately after B in the baseline and private cases. It validates all arc-specific rank changes, both strict and weak failure conditions, and the control that a skipped comparison never fails. The explicit dynamic program over the labelled DAG checks the largest number of failures under each reader and under the across-reader rule.

In exhaustive mode, the verifier enumerates the terminal paths and verifies the reachable selection sets. It also checks every possible reported comparison subset and recovers the optimal reported lengths for every tested budget.

| Menu size h | Comparisons r | Original cases | DAG states | DAG arcs | Terminal paths checked | Report subsets checked |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 1,796 | 6 | 6 | 4 | 4 |
| 2 | 5 | 3,596 | 15 | 21 | 16 | 32 |
| 3 | 4 | 5,876 | 14 | 19 | 15 | 16 |
| 4 | 6 | 13,604 | 25 | 38 | 57 | 64 |
| 6 | 9 | 40,556 | 49 | 81 | 466 | 512 |
| 8 | 12 | 90,164 | 81 | 140 | 3,797 | 4,096 |

All six exhaustive runs passed. Four tests also passed. They rebuild complete entrant score tables and rerank the terminal policies of a small DAG, verify the continuous-reader and free-placement boundary examples, and reject invalid parameters.

Run from the project root using standard-library Python.

~~~sh
python3 -B menus/three/verify.py --exhaustive
python3 -B menus/three/test_verify.py
~~~

The verifier also accepts optional repeated pairs such as --case 3 4. Run without exhaustive mode to check ranks, arc algebra and the full-list dynamic-programming invariants for larger parameters.

