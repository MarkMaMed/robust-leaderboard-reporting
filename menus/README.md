# Finite readers, alternative baselines and one possible exit

Run from the bundle root on Linux with Python 3.10 or newer, NumPy, SciPy with HiGHS, and g++ supporting C++17. The first argument is the directory of twelve pinned CSV files produced by the full replay. Use a new output directory.

    bash menus/replay.sh replay-full/inputs replay-menus 3

For the constructions alone, run the following commands. These checks use exact integers or rational arithmetic.

    python3 menus/two_readers.py
    python3 menus/bridge.py

The two-reader test explicitly inserts the entrant and checks the decrease for all pairs of qualifying directions on several small instances. The bridge test computes prefix maxima and checks the constants for the multi-loss proof. The two restrictions use different constructions.

## Empirical checks

See PLAN.md for the scope chosen after the original analyses. The finite menus all include equal weighting. The minus, tilt and axes panels respectively add uniform weight on all but one metric, a 25% shift toward one metric, and all mass on one metric, for each metric. These panels are sensitivity tests. Equal-weight coverage is evaluated against the full set of legal releases on each view. The column conditional first requires maximum length. The indicator omit removes two disputed rows from the four cellular views before constructing the menus and reports. No corrected scores are imputed.

The outputs views.csv and restore.csv have 96 and 104 rows. The latter contains counts of conflict edges in observed restorations. The strict and equal columns both concern equal weights. The common and across columns use the full simplex. Each omitted case configuration stays frozen across its release scenarios. Generated JSON files index lists by position in the filtered directed-pair sequence for the panel.

The main solver uses the archived weak orders to construct template rank changes. The separate checker starts from the pinned CSVs, reconstructs profiles and checks selections against every exit. It uses the alternate vertex enumeration and ratio checks in blocks/graph.cpp for continuous graphs and reuses the integer quota bounds in live/verify.py. The integer upper bounds and feasible lists can be checked without trusting the floating-point optimizer. The verifier shares those two components with other parts of the artifact.

