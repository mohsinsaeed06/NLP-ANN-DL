import unittest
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

    def test_relu_and_gradient(self):
        for x, y, grad in [(-2, 0, 0), (0, 0, 0), (2, 2, 1)]:
            self.assertEqual(relu(x), y)
            self.assertEqual(relu_grad(x), grad)
