import unittest
from math import isfinite

from ann.perceptron import Perceptron


class PerceptronTests(unittest.TestCase):
    x = [(0, 0), (0, 1), (1, 0), (1, 1)]

    def test_learns_and(self):
        labels = [0, 0, 0, 1]
        model = Perceptron().fit(self.x, labels)
        self.assertEqual([model.predict(row) for row in self.x], labels)
        self.assertTrue(model.converged_)
        self.assertEqual(model.errors_[-1], 0)
        self.assertLess(model.epochs_, model.max_epochs)

    def test_learns_or(self):
        labels = [0, 1, 1, 1]
        model = Perceptron().fit(self.x, labels)
        self.assertEqual([model.predict(row) for row in self.x], labels)
        self.assertTrue(model.converged_)

    def test_repeated_fit_resets_model(self):
        model = Perceptron().fit(self.x, [0, 0, 0, 1])
        model.fit(self.x, [0, 1, 1, 1])
        fresh = Perceptron().fit(self.x, [0, 1, 1, 1])
        self.assertEqual((model.w, model.b, model.errors_),
                         (fresh.w, fresh.b, fresh.errors_))

    def test_xor_stops_without_claiming_convergence(self):
        labels = [0, 1, 1, 0]
        model = Perceptron(max_epochs=25).fit(self.x, labels)
        self.assertEqual(model.epochs_, 25)
        self.assertEqual(len(model.errors_), 25)
        self.assertFalse(model.converged_)
        self.assertNotEqual([model.predict(row) for row in self.x], labels)

    def test_rejects_invalid_training_data(self):
        cases = [([], []), ([[]], [0]), ([(1, 2)], []),
                 ([(1, 2), (3,)], [0, 1]), ([(1, 2)], [2]),
                 ([(1, 2)], ["1"])]
        for x, y in cases:
            with self.subTest(x=x, y=y), self.assertRaises(ValueError):
                Perceptron().fit(x, y)

    def test_predict_requires_fit(self):
        with self.assertRaises(RuntimeError):
            Perceptron().predict((0, 1))

    def test_rejects_wrong_prediction_width(self):
        model = Perceptron().fit(self.x, [0, 0, 0, 1])
        for row in [(0,), (0, 1, 2)]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                model.predict(row)

    def test_rejects_nonfinite_features(self):
        for value in [float("nan"), float("inf"), -float("inf")]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                Perceptron().fit([(value, 1)], [0])

    def test_rejects_overflowing_update_without_storing_infinities(self):
        model = Perceptron(lr=1e308, max_epochs=3)
        with self.assertRaisesRegex(ValueError, "scale features"):
            model.fit([(2.0, 2.0)], [0])
        self.assertTrue(all(isfinite(value) for value in model.w + [model.b]))
        self.assertFalse(model.converged_)

    def test_rejects_overflowing_prediction_score(self):
        model = Perceptron(lr=1.0).fit([(2.0, 2.0)], [0])
        for row in [(-1e308, -1e308), (-1e308, 1e308)]:
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "scale features"):
                model.predict(row)

    def test_rejects_invalid_settings(self):
        for lr in [0, -0.1, float("nan"), float("inf")]:
            with self.subTest(lr=lr), self.assertRaises(ValueError):
                Perceptron(lr=lr)
        for epochs in [0, -1, 1.5, True]:
            with self.subTest(epochs=epochs), self.assertRaises(ValueError):
                Perceptron(max_epochs=epochs)


if __name__ == "__main__":
    unittest.main()
