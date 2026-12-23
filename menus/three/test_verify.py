from fractions import Fraction
import unittest

from verify import build_dag, inverse, label_shift, make_blocks, path_subsets, rank_drop, verify


class FiniteMenuTests(unittest.TestCase):
    def test_complete_path_score_tables(self):
        h, r = 2, 3
        H, M, T, C, blocks = make_blocks(h, r)
        for path in path_subsets(build_dag(h, r), r):
            selection = dict(path)
            post = [[0] * r for _ in range(3)]
            for block in blocks:
                raw = tuple(2 * x for x in inverse(block.order))
                for j in range(3):
                    early = 0
                    if block.role == "baseline":
                        early = T - C
                    if block.role == "private" and block.candidate in selection:
                        early = C + label_shift(H, selection[block.candidate])[j]
                    assert 0 <= early <= block.count
                    for count, score in ((early, raw[r] + 1), (block.count - early, 2 * (r + 1))):
                        data = (*raw, score)
                        ordered = sorted(range(len(data)), key=data.__getitem__)
                        ranks = inverse(ordered)
                        for candidate in range(r):
                            post[j][candidate] += count * (ranks[r] - ranks[candidate])
            for b in range(1, h + 1):
                w = b * H, b * b, H * H - b * H - b * b
                observed = {a for a in range(r) if sum(w[j] * post[j][a] for j in range(3)) <= 0}
                self.assertEqual(observed, {a for a, label in path if label == b})

    def test_continuous_weight_extension(self):
        H = 5
        b = Fraction(3, 2)
        w = b * H, b * b, H * H - b * H - b * b
        self.assertGreater(min(w), 0)
        for a in (1, 2):
            self.assertEqual(sum(x * y for x, y in zip(label_shift(H, a), w)), Fraction(H * H, 2))

    def test_free_entrant_extension(self):
        h, r = 3, 4
        _, M, T, _, blocks = make_blocks(h, r)
        modified = [block for block in blocks if block.role in {"baseline", "private"}]
        gains = [sum(x.count * rank_drop(x.order)[a] for x in modified) for a in range(r)]
        self.assertEqual(gains, [T - 2 + M] * r)
        self.assertGreater(min(gains), T)

    def test_invalid_parameters(self):
        for h, r in ((1, 4), (2, 1), (2.5, 4), (2, True)):
            with self.subTest(h=h, r=r), self.assertRaises(ValueError):
                verify(h, r)


if __name__ == "__main__":
    unittest.main()

