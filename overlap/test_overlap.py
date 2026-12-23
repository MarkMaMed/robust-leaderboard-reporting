from fractions import Fraction
from itertools import combinations
from random import Random
from unittest import TestCase, main

from check import overlap, overlap_reverse


def exact_vertices(a, b):
    axes = list(zip(a, b))
    points = list(axes)
    for first, second in combinations(axes, 2):
        for column in (0, 1):
            lo, hi = first[column], second[column]
            if lo * hi < 0:
                portion = Fraction(lo, lo - hi)
                points.append(tuple(x + portion * (y - x) for x, y in zip(first, second)))
    return any(x >= 0 and y >= 0 for x, y in points)


class QualificationTests(TestCase):
    def test_corner_and_boundary(self):
        for a, b, expected in (
            ((0, -1), (2, 1), True),
            ((1, -1), (-1, 1), True),
            ((1, -2), (-2, 1), False),
            ((1, -1), (-1, 0), False),
            ((-1, 2, -2), (2, -1, -2), True),
        ):
            self.assertEqual(overlap(a, b), expected)
            self.assertEqual(overlap_reverse(a, b), expected)

    def test_integer_checks_against_fractional_vertices(self):
        rng = Random(101)
        for size in range(2, 7):
            for _ in range(100):
                a, b = (tuple(rng.randint(-9, 9) for _ in range(size)) for _ in range(2))
                expected = exact_vertices(a, b)
                self.assertEqual(overlap(a, b), expected)
                self.assertEqual(overlap_reverse(a, b), expected)


if __name__ == "__main__":
    main()

