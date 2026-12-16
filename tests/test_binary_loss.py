import unittest
from math import isclose, log
from ann.binary_loss import bce


class BinaryLossTests(unittest.TestCase):
    def test_zero_logit(self):
        for y in (0, 1):
            loss, grad = bce(0, y)
            self.assertAlmostEqual(loss, log(2))
            self.assertEqual(grad, 0.5 - y)

    def test_gradient_matches_finite_difference(self):
        h = 1e-5
        for z in (-3, 0, 3):
            for y in (0, 1):
                numeric = (bce(z + h, y)[0] - bce(z - h, y)[0]) / (2 * h)
                self.assertAlmostEqual(bce(z, y)[1], numeric, places=8)

    def test_extreme_logits(self):
        self.assertEqual(bce(1000, 0), (1000, 1.0))
        self.assertEqual(bce(-1000, 1), (1000, -1.0))
        for z, y in ((40, 1), (-40, 0)):
            loss, grad = bce(z, y)
            self.assertTrue(isclose(loss, 4.248354255291589e-18, rel_tol=1e-12))
            self.assertTrue(isclose(abs(grad), loss, rel_tol=1e-12))
            self.assertEqual(grad < 0, bool(y))

    def test_invalid_inputs(self):
        for z, y in ((0, 2), (0, 0.5), (float("inf"), 1), (float("nan"), 0)):
            with self.assertRaises(ValueError):
                bce(z, y)
