import unittest
import numpy as np
from score_v8 import fuse
from score_v7 import calibrate_score
from evaluate import parse_score, summarize
from transfer_report import qwk
from experiments import repeated


class Scoring(unittest.TestCase):
    def test_fusion(self):
        scores = fuse(np.array([18, 20, 11]), np.array([0, 20, 11]))
        np.testing.assert_equal(scores, [0, 20, 11])

    def test_calibration(self):
        self.assertEqual(calibrate_score("hello", 0), 0)
        self.assertLessEqual(abs(calibrate_score("hello", 12) - 12), 2)
        with self.assertRaises(ValueError):
            parse_score("12.3")

    def test_qwk(self):
        g, p = np.array([4.0, 11.0, 14.0]), np.array([5.0, 12.0, 13.0])
        rows = [dict(sample_id=i, gold=float(v)) for i, v in enumerate(g)]
        self.assertAlmostEqual(
            qwk(g, p), summarize(rows, dict(enumerate(p.tolist())))["qwk"], 6
        )

    def test_support_only(self):
        x = np.linspace(4, 18, 2000).reshape(-1, 1)
        y = x.ravel().copy()
        normal = repeated(x, y, False)
        y[1000:] = 29 - y[1000:]
        self.assertGreater(
            normal[100]["qwk"]["mean"], repeated(x, y, False)[100]["qwk"]["mean"]
        )
