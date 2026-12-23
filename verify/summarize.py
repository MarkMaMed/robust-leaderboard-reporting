import math
from collections import Counter
from fractions import Fraction

from check import CAPS, ROOT, SPACES, read_csv


def main():
    results = read_csv(ROOT / "views.csv")
    comparisons = read_csv(ROOT / "comparison.csv")
    archived = read_csv("bounded/aggregate.csv")
    totals = []
    for space in SPACES:
        entries = [r for r in comparisons if r["space"] == space]
        lines = [f"{space}: {sum(int(r['anchor_masks']) for r in entries)} anchor masks, "
                 f"{sum(int(r['graph_edges']) for r in entries)} graph edges"]
        for cap in ("cap1", "cap2", "cap3", "all"):
            keys = ("full", "full_additional", "coverage_mask_difference", "half_coverage_mask_difference",
                    "min_solutions", "min_additional", "half_tied_exact_intersection")
            lines.append(f"{cap}: {', '.join(f'{k}={sum(int(r[cap + chr(95) + k]) for r in entries)}' for k in keys)}")
            lines.append(f"{cap} policy equality (exact, greedy, top): "
                         f"{Counter(r[cap + '_policy_matches'] for r in entries)}")
        for cap in CAPS:
            stored = next(r for r in archived if r["space"] == space and r["cap"] == cap)
            rows = [r for r in results if r["space"] == space and r["cap"] == cap]
            for key, value in stored.items():
                if key in ("space", "cap"):
                    continue
                if key.startswith("random"):
                    metric = key.removesuffix("_fraction")
                    expected = sum(Fraction(int(r[metric + "_num"]), int(r["half_subsets"])) for r in rows)
                    if key.endswith("_fraction"):
                        assert expected == Fraction(value)
                    else:
                        assert abs(float(value) - float(expected)) < 1e-10
                elif key == "greedy_matches_exact_views":
                    assert sum(r["greedy"] == r["exact"] for r in rows) == int(value)
                else:
                    assert sum(int(r[key]) for r in rows) == int(value)
        totals.extend(lines)
    selected = [r for r in results if r["cap"] == "1" and r["tag"] in ("cellular_iid_100", "chemical_combo_100")]
    count = 0
    for row in selected:
        available = int(row["m"]) - 2
        limit = 3 if row["tag"] == "cellular_iid_100" else available
        count += int(row["eligible"]) * sum(math.comb(available, k) for k in range(1, limit + 1))
    assert count == 77499
    totals.append("Matched all eight saved aggregate rows and appendix validation denominator 77,499.")
    summary = "\n".join(totals) + "\n"
    print(summary, end="")
    (ROOT / "summary.txt").write_text(summary)


if __name__ == "__main__":
    main()

