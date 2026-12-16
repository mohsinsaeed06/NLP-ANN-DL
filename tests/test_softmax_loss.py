import unittest
from math import exp, isclose, log

from ann.softmax_loss import softmax_cross_entropy


class SoftmaxLossTests(unittest.TestCase):
    def test_equal_logits(self):
        p, loss, grad = softmax_cross_entropy([0, 0, 0], 1)
        self.assertEqual(p, [1 / 3] * 3)
        self.assertAlmostEqual(loss, log(3))
        self.assertAlmostEqual(grad[1], -2 / 3)
        self.assertAlmostEqual(sum(grad), 0)

    def test_large_logits_and_shift_invariance(self):
        base = softmax_cross_entropy([2, 1, -1], 2)
        shifted = softmax_cross_entropy([1002, 1001, 999], 2)
        self.assertEqual(base, shifted)
        p, loss, grad = softmax_cross_entropy([1000, -1000], 1)
        self.assertEqual(p, [1.0, 0.0])
        self.assertEqual(loss, 2000)
        self.assertEqual(grad, [1.0, -1.0])

    def test_confident_prediction_retains_small_loss(self):
        _, loss, gradient = softmax_cross_entropy([40, 0], 0)
        expected = exp(-40)
        self.assertTrue(isclose(loss, expected, rel_tol=1e-12))
        self.assertTrue(isclose(gradient[0], -expected, rel_tol=1e-12))

    def test_gradient_matches_finite_difference(self):
        logits = [0.2, -0.4, 1.7]
        _, _, grad = softmax_cross_entropy(logits, 1)
        h = 1e-5
        for i, actual in enumerate(grad):
            plus, minus = logits.copy(), logits.copy()
            plus[i] += h
            minus[i] -= h
            expected = (softmax_cross_entropy(plus, 1)[1]
                        - softmax_cross_entropy(minus, 1)[1]) / (2 * h)
            self.assertAlmostEqual(actual, expected, places=7)

    def test_invalid_arguments(self):
        for logits, target in (([], 0), ([0], 0), ([0, float("inf")], 0),
                               ([0, float("nan")], 0), ([0, 1], -1),
                               ([0, 1], 2), ([0, 1], True), ([0, 1], 0.5)):
            with self.subTest(logits=logits, target=target), self.assertRaises(ValueError):
                softmax_cross_entropy(logits, target)
