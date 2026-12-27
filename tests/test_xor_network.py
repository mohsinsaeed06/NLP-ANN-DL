import unittest

from ann.xor_network import DATA, INITIAL, forward, gradient, loss, train


class XorNetworkTests(unittest.TestCase):
    def test_gradient_matches_finite_difference(self):
        h = 1e-5
        for i, actual in enumerate(gradient(INITIAL)):
            plus, minus = list(INITIAL), list(INITIAL)
            plus[i] += h
            minus[i] -= h
            expected = (loss(plus) - loss(minus)) / (2 * h)
            with self.subTest(parameter=i):
                self.assertAlmostEqual(actual, expected, places=7)

    def test_training_learns_xor(self):
        p = train()
        self.assertLess(loss(p), 0.001)
        self.assertLess(loss(p), loss(INITIAL))
        for row, target in DATA:
            self.assertEqual(int(forward(p, row)[2] >= 0.5), target)


    def test_invalid_epoch_counts(self):
        for epochs in (0, -1, 1.5, True):
            with self.subTest(epochs=epochs), self.assertRaises(ValueError):
                train(epochs=epochs)

    def test_invalid_learning_rates(self):
        for lr in (0, -0.1, float("nan"), float("inf"), -float("inf")):
            with self.subTest(lr=lr), self.assertRaises(ValueError):
                train(lr=lr)

    def test_single_training_step(self):
        self.assertNotEqual(train(epochs=1, lr=0.1), list(INITIAL))


if __name__ == "__main__":
    unittest.main()
