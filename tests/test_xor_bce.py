import unittest

from ann.activations import sigmoid
from ann.xor_bce import loss_and_gradient, train
from ann.xor_network import DATA, INITIAL, forward


class XorBCETests(unittest.TestCase):
    def test_gradient_matches_finite_difference(self):
        h = 1e-5
        _, gradient = loss_and_gradient(INITIAL)
        for i, value in enumerate(gradient):
            plus, minus = list(INITIAL), list(INITIAL)
            plus[i] += h
            minus[i] -= h
            expected = (loss_and_gradient(plus)[0] - loss_and_gradient(minus)[0]) / (2 * h)
            with self.subTest(parameter=i):
                self.assertAlmostEqual(value, expected, places=7)

    def test_training_learns_xor(self):
        p = train()
        self.assertLess(loss_and_gradient(p)[0], 0.02)
        for row, target in DATA:
            prob = sigmoid(forward(p, row)[2])
            self.assertEqual(int(prob >= 0.5), target)
            self.assertLess(abs(prob - target), 0.05)

    def test_invalid_training_settings(self):
        for epochs, lr in ((0, 0.5), (True, 0.5), (1, 0), (1, float("nan"))):
            with self.subTest(epochs=epochs, lr=lr), self.assertRaises(ValueError):
                train(epochs, lr)
