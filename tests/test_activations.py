import unittest
from math import isclose
from ann.activations import sigmoid, relu, sigmoid_grad, relu_grad


class ActivationTests(unittest.TestCase):
    def test_sigmoid_limits(self):
        self.assertEqual(sigmoid(0), 0.5)
        self.assertEqual(sigmoid(-1000), 0.0)
        self.assertEqual(sigmoid(1000), 1.0)
        self.assertAlmostEqual(sigmoid(-2) + sigmoid(2), 1.0)

    def test_sigmoid_gradient(self):
        h = 1e-5
        for x in (-3, 0, 3):
            numerical = (sigmoid(x + h) - sigmoid(x - h)) / (2 * h)
            self.assertAlmostEqual(sigmoid_grad(x), numerical, places=8)

    def test_sigmoid_gradient_in_tails(self):
        expected = 4.248354255291589e-18
        for x in (-40, 40):
            with self.subTest(x=x):
                self.assertTrue(isclose(sigmoid_grad(x), expected, rel_tol=1e-12,
                                        abs_tol=0.0))
        self.assertEqual(sigmoid_grad(0), 0.25)
        self.assertEqual(sigmoid_grad(-1000), 0.0)
        self.assertEqual(sigmoid_grad(1000), 0.0)

    def test_relu_and_gradient(self):
        for x, y, grad in [(-2, 0, 0), (0, 0, 0), (2, 2, 1)]:
            self.assertEqual(relu(x), y)
            self.assertEqual(relu_grad(x), grad)
