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


    def test_finite_learning_rate_can_overflow_updates(self):
        with self.assertRaisesRegex(ValueError, "reduce the learning rate"):
            train(epochs=2, lr=1e308)


if __name__ == "__main__":
    unittest.main()
