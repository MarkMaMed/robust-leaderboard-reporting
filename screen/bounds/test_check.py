from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import unittest

import check


class DriftAuditTests(unittest.TestCase):
    bundle = Path.cwd()
    work = Path(__import__("tempfile").gettempdir())
    fixtures = Path("screen/bounds/certificates")

    @classmethod
    def setUpClass(cls):
        cls.board = check.raw_inputs(cls.bundle)
        cls.original = check.json_file(cls.fixtures / "zero_0.json")

    def expect_invalid(self, tag, mutate, reason):
        data = deepcopy(self.original)
        mutate(data)
        path = self.work / f"mutated_{tag}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, reason):
            check.verify_one(path, self.board, "zero", 0)

    def test_score_bounds(self):
        def mutate(data):
            data["worlds"][0][1][0][0] = "999"
        self.expect_invalid("bounds", mutate, "outside its row-specific legal interval")

    def test_competition_rank(self):
        def mutate(data):
            ranks = data["worlds"][0][0][0]
            ranks[0] = ranks[0] % 50 + 1
        self.expect_invalid("rank", mutate, "rerank disagrees")

    def test_incoming_fixed_cut(self):
        def mutate(data):
            data["events"][0][5][0] = 0
        self.expect_invalid("incoming", mutate, "illegal #51 cut")

    def test_incoming_free_cuts(self):
        def mutate(data):
            data["events"][0][5][3:] = [0, 0, 0, 0]
        self.expect_invalid("free", mutate, "fails direct seven-column reversal replay")

    def test_zero_multiplier(self):
        def mutate(data):
            data["rejected"][0][1] = [0] * 26
        self.expect_invalid("coefficient", mutate, "nonnegative exclusion bound")

    def test_missing_positive(self):
        self.expect_invalid("positive", lambda data: data["events"].pop(0), "missing exclusion")

    def test_missing_exclusions(self):
        self.expect_invalid("negative", lambda data: data["rejected"].clear(), "missing exclusion")

    def test_old_candidate_count(self):
        def mutate(data):
            data["candidates"] = 2052
        self.expect_invalid("counter", mutate, "candidate")
    
    def test_left_closed_cut(self):
        levels = tuple(map(Fraction, (1, 2, 3)))
        self.assertEqual(check.caps(levels, Fraction(2), Fraction(2)), (2,))
        self.assertEqual(check.caps(levels, Fraction(0), Fraction(3)), (0, 1, 2, 3))
        self.assertEqual(check.score_at_cut(levels, Fraction(0), Fraction(3), 2), 2)


if __name__ == "__main__":
    unittest.main()

