# Entry-only loss thresholds by case

The three rules hold eligibility fixed at a quarter rank. Count a failure if the surviving lead is at most zero, strictly negative or at most -1/20. Each test keeps the same weights before and after entry. For strict constraints, clip the closed polytope and require every designated inequality to be slack at some vertex. Their average makes all designated inequalities slack. In the fractional test both individual inequalities and their shared sum must be strict. In the integral test only the two realized losses must be strict.

From the extracted root after the full replay, in a fresh working directory under the package:

    mkdir replay-rules
    g++ -std=c++17 -O3 templates/independent.cpp -o replay-rules/solver
    python3 loss_rule/strict.py --inputs replay-full/inputs --solver replay-rules/solver --output replay-rules --workers 2
    cmp loss_rule/views.csv replay-rules/views.csv
    cmp loss_rule/totals.csv replay-rules/totals.csv

The output records each integer optimum and its fractional counterpart, verifying agreement between upper and lower bounds. The order of index lists follows views.csv. The eligible ordering is the same as census/. The program checks inclusion across rules for both graphs. The discrepancy between graphs need not be nested. The retained_shorter column counts lists shortened under both the baseline rule and the row's rule. The retained_excess column counts fractional-only edges common to both rules.

To check the 24 fixed additional cases from crosscheck/ with a distinct vertex enumeration and a coloring bound:

    g++ -std=c++20 -O3 -fPIC -shared loss_rule/boundary.cpp -o loss_rule/boundary.so
    python3 loss_rule/independent.py --inputs replay-full/inputs --output replay-rules/sample.csv
    cmp loss_rule/sample.csv replay-rules/sample.csv

This separate check covers 288 optima across the three rules. The signed-minor routine is specific to the bounded coefficients and dimensions here. See example.json for a deliberately chosen strict example with all weights positive. The example illustrates the mechanism and does not estimate frequency.

## All cases with an independent algorithm

From the extracted root on Linux, use the same C++20 build of boundary.so described above. The process pool uses fork. With few workers the full run can take hours.

    g++ -std=c++20 -O3 -fPIC -shared loss_rule/boundary.cpp -o loss_rule/boundary.so
    python3 loss_rule/all_cases.py --inputs replay-full/inputs --workers 2 --compare --output all_verified.csv
    gzip -dc loss_rule/all_verified.csv.gz | cmp - all_verified.csv

The verifier first checks the full set of case keys from the original orders. For each case, loss rule and weight domain it uses signed minors to recover the admissible intersections, verifies the two selected lists pair by pair and uses complement-graph coloring to exclude any larger list. With --compare it also checks all edges against a separate clipping implementation. The files contain 52,020 pairs of graph digests and 104,040 optimal list lengths. The rows are not independent replications. Each digest is SHA-256 on sorted pairs of zero-based direction indices, each index encoded as a four-byte unsigned big-endian integer. Omitting --compare skips the primary solver call and still checks all lists and upper bounds.

For a short test of both empirical examples and the rounding argument use python3 loss_rule/check_placement_bound.py --inputs replay-full/inputs.
