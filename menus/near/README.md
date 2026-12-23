# Near-equal template policies with exits

Across the 12 primary views, 958 comparisons qualify somewhere in the near-equal simplex and 750 qualify at equal weights. The values below sum separate optimizations by view. Each cell reports the per-reader result followed by the across-reader result.

| Template family | Conflict edges | Maximum length | Maximin equal-weight coverage | Coverage at maximum length |
|---|---:|---:|---:|---:|
| Fixed template | 1,351 / 3,370 | 694 / 600 | 474 / 446 | 468 / 445 |
| One dataset exception | 2,891 / 7,090 | 639 / 570 | 454 / 429 | 452 / 428 |

An update may omit no model or one model and add no entrant or one entrant. A fixed entrant copies a surviving template in every dataset. The broader family may switch to another surviving template for one entire dataset. Comparisons with a missing endpoint do not count as a loss or contribute to equal-weight coverage.

For g metrics, write a near-equal reader as w_j = 3/(4g) + x_j/4 with x in the full simplex. Multiplying the linear form by 4g gives its transformed coordinates 3 times the sum of the original coordinates plus g times each coordinate. This transformation is used for both qualification and the updated margins. Independent verification starts from pinned raw rankings, reconstructs the profile tensors, checks every same-reader graph with both exact C++ algorithms, compares the resulting edge sets to the saved certificates, and validates actual equal-weight coverage over the full scenario family. Integer quota proofs certify each reported upper bound. Fixed same-reader graphs also match the archived near-equal fixed-template graphs. Each parallel view uses a private graph input directory.

## Offline commands

Use a v18 bundle directory and the 12 pinned raw CSVs. The solver requires Python with NumPy and SciPy, plus a C++17 compiler. From the project root, set BUNDLE and INPUTS to those directories or use the paths below for this run.

~~~sh
BUNDLE=.
INPUTS=replay-full/inputs
RESULTS=replay-near
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B menus/near/replay.py --bundle "$BUNDLE" --inputs "$INPUTS" --output "$RESULTS" --workers 2
python3 -B menus/near/replay.py --bundle "$BUNDLE" --inputs "$INPUTS" --output "$RESULTS" --workers 2 --verify
~~~

The completed run used results as its output directory. Its views.csv has 24 panel rows, totals.csv has the two aggregate rows, and each view has one JSON file containing the ordered comparisons, exact graph edges and selected lists. Both commands returned exit code zero. The independent run verified 48 policies.

