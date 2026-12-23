# Coverage certificate verification

The verifier now checks the certificate schema before using supplied values in rank arithmetic, indexing, and set operations. Common witness weights must be nonnegative integers with positive total mass and the stated domain bounds. Witness shifts must contain two integers per criterion, lie in the case-count bounds, and satisfy the jointly attainable integer frontier. Rank totals and dot products preserve exact integer arithmetic. Indices, exits, candidate lists, objective values, graph counts, and reported worst releases are checked against their dimensions and policy bounds. The JSON reader rejects duplicate fields and floating-point or non-finite literals. Solution tables must contain exactly one row per setting.

The regression fixture consists of three strict orders: `abcd`, `badc`, and `cdab`. With pairs `a > b` and `c > d`, both original rank-sum leads are 1, or 1/3 per case. The old verifier accepted shifts of -1/2 for both comparisons because it truncated the positive post-entry rank-sum leads of 1/2 to zero. The revised verifier rejects the shifts before computing any lead. An integral positive control exercises the same witness path.

Replace `reader_coverage/verify.py` and `reader_coverage/solve.py` together. The solver file holds the shared graph and integer validation routines. The optimization model, thresholds, and published output formats are unchanged. `test_verify.py` can sit beside the two scripts and run with `python3 test_verify.py`.

## Reproduction results

The archived and regenerated solutions each pass all 96 certificate checks. The regenerated per-view and aggregate CSVs match the archived files byte for byte. On the full simplex with entry and optional exit, maximum coverage is **183 per reader and 126 across readers**. Maximum coverage among each graph's longest lists is **173 per reader and 125 across readers**.

To verify the archived solutions from an unpacked bundle, copy the three input result files to a writable directory. The verifier writes its output in the selected results directory.

```bash
bundle=/path/to/unpacked/bundle
inputs=/path/to/public/ranking/csvs
out=/path/to/writable/output
coverage="$bundle/reader_coverage"

mkdir -p "$out/published" "$out/regenerated"
cp "$coverage/results/"{solutions.json,totals.csv,views.csv} "$out/published/"
python3 "$coverage/test_verify.py"
python3 "$coverage/solve.py" --bundle "$bundle" \
    --reader-graphs "$coverage/reader-graphs" --output "$out/regenerated"
for name in views.csv totals.csv; do
    cmp "$coverage/results/$name" "$out/regenerated/$name"
done
for kind in published regenerated; do
    python3 "$coverage/verify.py" --bundle "$bundle" --inputs "$inputs" \
        --reader-graphs "$coverage/reader-graphs" --results "$out/$kind"
done
```
