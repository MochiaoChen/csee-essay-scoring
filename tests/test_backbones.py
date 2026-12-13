import unittest
import numpy as np
from matched import compare


class PairedComparison(unittest.TestCase):
    def test_identical_scores(self):
        y = np.arange(21, dtype=float)
        result = compare(y, {"candidate": y, "baseline": y}, reference="baseline")
        self.assertNotIn("mae_delta_ci95", result["baseline"])
        self.assertEqual(result["candidate"]["qwk_delta_ci95"], [0, 0])
        self.assertEqual(result["candidate"]["mae_delta_ci95"], [0, 0])
