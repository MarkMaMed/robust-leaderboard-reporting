"""Regression tests for integer and schema checks in the coverage certificate."""

import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from solve import DOMAINS, MODES, POLICIES, load_case, read_json
from verify import check_csv, dot, read_solutions, validate_result, verify_shared_witnesses


def rank_sums(ranks):
    m = ranks.shape[2]
    return np.array([
        (1 + (ranks[..., None] > ranks[:, :, None, [i for i in range(m) if i != drop]]).sum(axis=-1)).sum(axis=0)
        for drop in range(-1, m)
    ])


def witness_input(row, *, pairs=None, space="simplex", policy="addition"):
    return {
        "space": space,
        "pairs": [[0, 1], [2, 3]] if pairs is None else pairs,
        "results": {name: {"witnesses": [row] if name == policy else []} for name in POLICIES},
    }


class CommonWitnessTests(unittest.TestCase):
    # Strict orders abcd, badc, cdab. Both original leads are one rank sum.
    ranks = np.array([[[1, 2, 3, 4]], [[2, 1, 4, 3]], [[3, 4, 1, 2]]], dtype=np.int64)

    def verify(self, row, **kwargs):
        return verify_shared_witnesses(witness_input(row, **kwargs), self.ranks, rank_sums(self.ranks))

    def test_fractional_frontier_regression(self):
        before = rank_sums(self.ranks)[0, 0]
        self.assertEqual((before[1] - before[0], before[3] - before[2]), (1, 1))
        with self.assertRaisesRegex(ValueError, "common shift"):
            self.verify([0, 1, -1, [1], [[-0.5, -0.5]]])

    def test_valid_integral_witness_and_overlap(self):
        ranks = np.array([[[1, 2, 2, 4]], [[1, 2, 2, 4]], [[1, 2, 2, 4]], [[3, 1, 1, 4]]], dtype=np.int64)
        record = witness_input([0, 1, -1, [1], [[-1, -1]]], pairs=[[0, 1], [0, 2]], space="near")
        self.assertEqual(verify_shared_witnesses(record, ranks, rank_sums(ranks)), 1)

    def test_feasible_cuts_with_an_unqualified_direction(self):
        with self.assertRaisesRegex(ValueError, "does not qualify"):
            self.verify([0, 1, -1, [1], [[-2, -1]]], pairs=[[1, 0], [2, 3]])

    def test_feasible_cuts_with_a_positive_post_update_lead(self):
        with self.assertRaisesRegex(ValueError, "retains a positive lead"):
            self.verify([0, 1, -1, [1], [[-1, 0]]])

    def test_invalid_dimensions_range_and_schema(self):
        for row in (
            [0, 1, -1, [1], [[-1, False]]],
            [0, 1, -1, [1], [[-4, 0]]],
            [0, 1, -1, [1], [[-1]]],
            [0, 1, -1, [1], [[0, 0], [0, 0]]],
            [0, 1, -1, [1], {"0": [-1, 0]}],
            [0, 1, -1, [1], None],
            [0, 1, -1, [1]],
            [0, 1, -1, [1], [[-1, -1]]],
            [False, 1, -1, [1], [[-1, 0]]],
            [0, 2, -1, [1], [[-1, 0]]],
            [1, 0, -1, [1], [[-1, 0]]],
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.verify(row)
        common = witness_input([0, 1, -1, [1], [[-1, 0]]])
        with self.assertRaisesRegex(ValueError, "rank and sum tensors"):
            verify_shared_witnesses(common, self.ranks, rank_sums(self.ranks)[:-1])

    def test_bad_weights_and_exits(self):
        for weights in ([1.0], [True], [0], [-1], [], [1, 1], "1", [float("nan")]):
            with self.subTest(weights=weights), self.assertRaisesRegex(ValueError, "common weights"):
                self.verify([0, 1, -1, weights, [[-1, 0]]])
        for drop in (-1.0, False, -2, 4, 0):
            with self.subTest(drop=drop), self.assertRaisesRegex(ValueError, "common exit"):
                self.verify([0, 1, drop, [1], [[-1, 0]]], policy="both")
        with self.assertRaisesRegex(ValueError, "release policy"):
            self.verify([0, 1, 0, [1], [[-1, 0]]])
        twice = np.broadcast_to(self.ranks, (3, 2, 4))
        common = witness_input([0, 1, -1, [1, 0], [[-1, 0], [-1, 0]]], space="near")
        with self.assertRaisesRegex(ValueError, "near-equal"):
            verify_shared_witnesses(common, twice, rank_sums(twice))

    def test_dot_uses_exact_integer_arithmetic(self):
        self.assertEqual(dot([10**50], [np.int64(-5)]), -5 * 10**50)
        with self.assertRaises(TypeError):
            dot([1], [0.5])
        with self.assertRaises(ValueError):
            dot([True], [3])
        with self.assertRaises(ValueError):
            dot([1, 2], [3])


class TableAndSolutionTests(unittest.TestCase):
    def test_selected_indices_counts_and_releases(self):
        good = {"indices": [0, 2], "minimum": 1, "worst": [{"exit": 1, "tied_to": 0}]}
        self.assertEqual(validate_result(good, 3, 4, "both", {(0, 1)}, "test"), ([0, 2], {1: 0}))
        for changed in (
            {"indices": [0, True]}, {"indices": [0, 2.0]}, {"indices": [0, 0]},
            {"indices": [0, 1]}, {"indices": [-1]}, {"indices": [3]},
            {"minimum": True}, {"minimum": 1.0}, {"minimum": 3},
            {"worst": []}, {"worst": [{"exit": True, "tied_to": 0}]},
            {"worst": [{"exit": 1, "tied_to": 1}]}, {"worst": [{"exit": 4, "tied_to": -1}]},
            {"worst": [{"exit": -1, "tied_to": 0.0}]}, {"worst": good["worst"] * 2},
            {"worst": [{"exit": -1, "tied_to": -1, "extra": 0}]},
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                validate_result(good | changed, 3, 4, "both", {(0, 1)}, "test")
        with self.assertRaises(ValueError):
            validate_result(good, 3, 4, "addition", {(0, 1)}, "test")

    def test_strict_json(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "data.json"
            for raw in ('{"x":0,"x":1}', '{"x":1.0}', '{"x":1e0}', '{"x":NaN}', '{"x":Infinity}'):
                path.write_text(raw)
                with self.subTest(raw=raw), self.assertRaises(ValueError):
                    read_json(path)

    def test_solution_table_rejects_duplicate_and_unknown_rows(self):
        rows = [
            dict(view="toy_100", space=d, update=p, mode=m, length=1, equal_eligible=1,
                 quota_masks_hex=["0x1"], coverage={}, longest={})
            for d in DOMAINS for p in POLICIES for m in MODES
        ]
        with TemporaryDirectory() as root:
            path = Path(root) / "solutions.json"
            path.write_text(json.dumps(rows))
            self.assertEqual(len(read_solutions(path, ["toy_100"])["toy_100"]), 8)
            for bad in (rows[:-1] + rows[:1], rows[:-1] + [rows[-1] | {"view": "other"}], rows[:-1]):
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    read_solutions(path, ["toy_100"])

    def test_csv_duplicate_missing_and_altered_count(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "tables.csv"
            for rows in ([["toy", "1"], ["toy", "1"]], [], [["toy", "1.0"]], [["toy", "1", "extra"]]):
                with path.open("w", newline="", encoding="utf-8") as stream:
                    csv.writer(stream).writerows([["view", "coverage"], *rows])
                with self.assertRaises(ValueError):
                    check_csv(path, ("view",), {("toy",): {"coverage": 1}})


class GraphSchemaTests(unittest.TestCase):
    def test_graph_certificates_reject_invalid_weights_steps_and_selection(self):
        policy = dict(eligible=2, zero=0, one=1, greedy=1, edges=1, nodes=0,
                      witnesses=[[0, 1, -1, [1], [[-1, -1]]]], risky=[], chosen=[0])
        common = dict(tag="toy_100", space="simplex", names=["a", "b", "c", "d"],
                      pairs=[[0, 1], [2, 3]], results=dict(deletion=policy, addition=policy, both=policy),
                      stats=dict.fromkeys(("fallbacks", "profiles", "searches", "boxes", "max_boxes", "root_only"), 0))
        across = dict(
            summary=dict(view="toy_100", space="simplex", update="addition", eligible=2, reader_edges=1,
                         union_edges=1, independent_edges=1, reader_length=1, union_length=1, independent_length=1,
                         union_on_stored=0, keep=1, contexts=1, corners=1, nodes=0, splits=0),
            pairs=common["pairs"], union=[[0, 1, -1, [1], [1], [0]]], separate=[[0, 1]],
            union_list=[0], separate_list=[0], keep=[0],
        )
        with TemporaryDirectory() as root:
            root = Path(root)
            (root / "entrant").mkdir()

            def run(record):
                path = root / "toy_100.simplex.addition.json.gz"
                path.write_bytes(gzip.compress(json.dumps(record).encode("utf-8")))
                return load_case(root, root, "toy_100", "simplex", "addition", 3, 1)

            (root / "entrant/toy_100.simplex.json.gz").write_bytes(gzip.compress(json.dumps(common).encode("utf-8")))
            self.assertEqual(run(across)[3], {"common": 1, "across": 1})
            for modified in (
                {"union": [[0, 1, -1, [True], [1], [0]]]},
                {"union": [[0, 1, -1, [1], [], [0]]]},
                {"union": [[0, 1, -1, [1], [1], [4]]]},
                {"union": [[0, 1, -1, [1], [1], [False]]]},
                {"union": [[0, 1, 0, [1], [1], [0]]]},
                {"union_list": [False]},
                {"pairs": [[0, 1], [2, True]]},
                {"summary": across["summary"] | {"reader_length": True}},
            ):
                with self.subTest(modified=modified), self.assertRaises(ValueError):
                    run(across | modified)


if __name__ == "__main__":
    unittest.main()
