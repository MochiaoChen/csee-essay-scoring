import unittest
import numpy as np
from offline import design, stats


class OfflineTests(unittest.TestCase):
    def test_unselected_support_does_not_change_predictions(self):
        rng = np.random.default_rng(5)
        cache = dict(
            style=rng.normal(size=1020),
            local=rng.normal(size=1020),
            sim=np.zeros((1020, 1000)),
        )
        ix = np.arange(10)
        y = np.arange(10.0)
        first = dict(design(cache, y, ix))
        cache["style"][10:1000] = 100
        second = dict(design(cache, y, ix))
        for name in first:
            np.testing.assert_allclose(first[name], second[name])
        np.testing.assert_array_equal(
            first["scores_text"].argsort(), first["batch_spread"].argsort()
        )

    def test_review_uses_raw_scores(self):
        gold = np.array([5.0] * 9 + [16.0])
        scores = np.array([12.0] * 9 + [12.1])
        result = stats(gold, scores)
        self.assertEqual(result[8], 0)
        np.testing.assert_equal(result[-2:], [1.0, 1.0])
