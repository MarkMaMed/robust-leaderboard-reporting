# Exact independent check of simultaneous losses

The check uses the archived CSV files and recomputes criterion-by-criterion competition ranks from strict score order. Primary genetic views omit the invalid CPA entry before computing the initial ranks. The archive corrections begin with the original ranks and then remove CPA. Chemical CPA entries remain in the primary input.

For each direction and departure, the two inequalities are expressed in the generating simplex's barycentric coordinates. To test whether a direction is individually feasible, intersect the simplex with its initial-lead inequality. The vertices of this intersection are surviving simplex vertices and crossings of the initial-lead boundary with simplex edges. A direction is individually feasible when its surviving-rank inequality holds at any of these vertices.

To compute the common-weight maximum, take all direction boundaries and enumerate independent sets of q - 1 boundaries, including the simplex's coordinate boundaries. The code enumerates this by positive support. For a support of size s, it chooses s - 1 non-simplex boundaries and computes a null vector with signed minors. A positive null vector can be normalized by its sum to recover a feasible weight. Zero coordinates are covered by smaller supports. A hyperplane with a weakly constant sign can bind only identically or along simplex faces, so it adds no new point in the interior of a support. Duplicate hyperplanes are combined.

To see completeness, choose a maximum-depth point and intersect the simplex with the inequalities of every region containing it. The resulting bounded polytope is nonempty and has a vertex where q - 1 homogeneous constraints are linearly independent. This vertex has at least the same depth. Each enumerated point is scored against all individually feasible regions, so no score can exceed the true maximum. The enumeration may stop once it matches their total count. All predicates use integer operations, including on equalities and lower-dimensional intersections. Each scenario checks the arithmetic bound for the minors and score sums.

From the project directory:

~~~sh
export PYTHONPATH="$PWD/src"
export TMPDIR="$PWD/vertices"
python3 vertices/prepare.py
g++ -O3 -std=c++17 -Wall -Wextra vertices/verify.cpp -o vertices/verify
for g in 4 6; do
    timeout 110s vertices/verify < "vertices/g$g.txt" > "vertices/g$g.tsv"
done
python3 vertices/summarize.py 4 6
~~~

Each TSV row contains the scenario identifier, individual count, common maximum, distinct eligible boundary count, number of cofactor tuples examined, number of feasible tuples scored, and the list of feasible directions' indices. Scenario identifiers and direction indices refer to the zero-based arrays in scenarios.json. The archived individual counts only determine processing order and serve as expected outputs. The enumerator receives the exact inequality coefficients and does not receive the archived counts, directions, or weights.

The combined summary records no mismatches across all 1,944 single and double withdrawal scenarios and all 12 correction scenarios. The compared fields are the individual direction sets, individual counts, and common-weight maxima.

