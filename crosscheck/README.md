# Independent check on another 24 cases

The fixed sample in sample.csv contains two cases per view, drawn outside the 82 first cases in slices. The seed is included as a record. The CSV identifies the exact selection. No independence of biological observations is assumed. This additional check was performed after the manuscript was frozen.

The program reranks from the published columns, enumerates possible joint cuts, checks halfspace intersections using signed minors and searches the complement graph with a coloring bound. It verifies selected sets and 96 maxima (24 cases, two weight domains, two graphs). It also compares the full roster of 8,670 case identifiers with the two-domain census and reaggregates its summaries. Only the sampled graphs are independently reconstructed by this check. The active-set program uses 128-bit integers and is scoped to the small dimensions and coefficients in this audit.

From the extracted root on Linux with GNU C++20 and the downloaded inputs:

    g++ -std=c++20 -O3 -fPIC -shared crosscheck/active.cpp -o crosscheck/active.so
    python3 crosscheck/audit.py --inputs replay-full/inputs --output crosscheck/recomputed.csv
    cmp crosscheck/recomputed.csv crosscheck/audit.csv
