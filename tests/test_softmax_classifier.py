import unittest

from ann.softmax_classifier import DATA, INITIAL, loss_and_gradient, predict, train


class SoftmaxClassifierTests(unittest.TestCase):
    def test_gradient_matches_finite_difference(self):
        parameters = [0.1, -0.2, 0.3, -0.1, 0.4, 0.0, 0.2, 0.1, -0.3]
        _, gradient = loss_and_gradient(parameters)
        h = 1e-5
        for i, actual in enumerate(gradient):
            plus, minus = parameters.copy(), parameters.copy()
            plus[i] += h
            minus[i] -= h
            expected = (loss_and_gradient(plus)[0] -
                        loss_and_gradient(minus)[0]) / (2 * h)
            with self.subTest(parameter=i):
                self.assertAlmostEqual(actual, expected, places=7)

    def test_training_reduces_loss_and_predicts_new_points(self):
        parameters = train()
        self.assertLess(loss_and_gradient(parameters)[0], 0.03)
        for row, target in DATA + [((3, 0), 0), ((0, 3), 1), ((-3, -3), 2)]:
            with self.subTest(row=row):
                self.assertEqual(predict(parameters, row), target)

    def test_invalid_training_settings(self):
        for epochs, lr in [(0, 0.2), (True, 0.2), (1.5, 0.2),
                           (2, 0), (2, -1), (2, float("nan"))]:
            with self.subTest(epochs=epochs, lr=lr), self.assertRaises(ValueError):
                train(epochs, lr)
