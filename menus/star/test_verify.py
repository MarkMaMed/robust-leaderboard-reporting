from collections import Counter
from fractions import Fraction
import unittest

from verify import BLOCKS, compressed_orders, inspect_orders, reference_counts, verify


class StarTests(unittest.TestCase):
    def test_dense_cases_match_compressed_cases(self):
        for r in (2, 3, 9):
            with self.subTest(r=r):
                all_blocks = tuple(
                    [block for block, count in zip(BLOCKS, counts) for _ in range(count)]
                    for counts in reference_counts(r)
                )
                dense = Counter()
                for index, blocks in enumerate(zip(*all_blocks)):
                    a = sorted(range(r), reverse=index >= 40 * r + 1)
                    c = sorted(range(r, 3 * r), reverse=index >= 40 * r)
                    groups = {"A": a, "C": c, "B": [3 * r]}
                    key = tuple(tuple(m for group in block for m in groups[group]) for block in blocks)
                    dense[key] += 1
                self.assertEqual(dense, Counter({orders: times for times, orders in compressed_orders(r)}))

    def test_small_r_clip_can_leave_full_window(self):
        end = tuple(map(Fraction, verify(2)["last_window"]))
        self.assertEqual(end, (Fraction(3, 5), Fraction(13, 20), Fraction(5, 8)))
        self.assertEqual(Fraction(verify(4)["last_window"][1]), Fraction(5, 8))

    def test_reject_modified_order(self):
        cases = compressed_orders(3)
        times, (left, right) = cases[0]
        bad_order = (*right[1:], right[0])
        cases[0] = times, (left, bad_order)
        with self.assertRaises(AssertionError):
            inspect_orders(3, cases)

    def test_reject_invalid_r(self):
        for value in (1, 0, -1, True, 2.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                compressed_orders(value)


if __name__ == "__main__":
    unittest.main()

