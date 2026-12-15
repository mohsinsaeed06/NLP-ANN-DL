import unittest

from ann.gradient_descent import fit, loss_and_gradients


class GradientDescentTests(unittest.TestCase):
    def test_gradients_against_finite_difference(self):
        data = [(-2, 1), (1, 3), (2, -1)]
        w, b, h = 0.4, -0.2, 1e-5
        _, dw, db = loss_and_gradients(data, w, b)
        numeric_w = (loss_and_gradients(data, w + h, b)[0]
                     - loss_and_gradients(data, w - h, b)[0]) / (2 * h)
        numeric_b = (loss_and_gradients(data, w, b + h)[0]
                     - loss_and_gradients(data, w, b - h)[0]) / (2 * h)
        self.assertAlmostEqual(dw, numeric_w, places=7)
        self.assertAlmostEqual(db, numeric_b, places=7)

    def test_learns_line(self):
        w, b, losses = fit([(-1, -1), (0, 1), (1, 3)])
        self.assertAlmostEqual(w, 2, places=6)
        self.assertAlmostEqual(b, 1, places=6)
        self.assertLess(losses[-1], 1e-10)
        self.assertEqual(len(losses), 201)
        self.assertTrue(all(a >= b for a, b in zip(losses, losses[1:])))

    def test_rejects_invalid_settings(self):
        for lr, steps in [(0, 1), (float("inf"), 1), (0.1, 0), (0.1, True)]:
            with self.subTest(lr=lr, steps=steps), self.assertRaises(ValueError):
                fit([(0, 1)], lr=lr, steps=steps)
        with self.assertRaises(ValueError):
            fit([])
