import unittest
import numpy as np
from objectives import fit_predict


class ObjectiveTests(unittest.TestCase):
    def test_increasing_signal(self):
        x = np.arange(1., 20.)[:, None]
        for method in ("ordinal", "pairwise", "mse"):
            p = fit_predict(x, x[:, 0], x, method)
            self.assertTrue(np.all(np.diff(p) > 0))
            self.assertTrue(np.all((p >= 0) & (p <= 20)))

    def test_tied_pairs(self):
        x = np.arange(10.)[:, None]
        p = fit_predict(x, np.full(10, 11.5), x[:2], "pairwise")
        np.testing.assert_equal(p, [11.5, 11.5])
