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

    def test_rejects_nonfinite_samples_and_parameters(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            for pair in ((value, 1), (1, value)):
                with self.subTest(sample=pair):
                    with self.assertRaisesRegex(ValueError, "Sample 2"):
                        fit([(0, 0), pair], steps=1)
                    with self.assertRaisesRegex(ValueError, "Weight|Bias"):
                        loss_and_gradients([(1, 1)], *pair)

    def test_huge_integers_raise_a_validation_error(self):
        with self.assertRaisesRegex(ValueError, "Sample 1 target"):
            fit([(1, 10 ** 400)], steps=1)
        with self.assertRaisesRegex(ValueError, "loss or gradient"):
            loss_and_gradients([(0, 10 ** 200)], 0, 0)

    def test_rejects_overflow_in_loss_and_gradient(self):
        for pair in ((0, 1e200), (1e308, 1)):
            with self.subTest(sample=pair):
                with self.assertRaisesRegex(ValueError, "loss or gradient"):
                    fit([pair], steps=1)

    def test_checks_last_update_and_final_loss(self):
        with self.assertRaisesRegex(ValueError, "coefficient update"):
            fit([(1, 1)], lr=1e308, steps=1)
        # The update stays finite, but squaring the next residual overflows.
        with self.assertRaisesRegex(ValueError, "loss or gradient"):
            fit([(1, 1)], lr=1e200, steps=1)

    def test_accepts_single_pass_samples_and_reuses_training_pairs(self):
        data = [(-1, -1), (0, 1), (1, 3)]
        self.assertEqual(loss_and_gradients(iter(data), 1, 0),
                         loss_and_gradients(data, 1, 0))
        self.assertEqual(fit(map(iter, data), steps=3), fit(data, steps=3))
        with self.assertRaises(ValueError):
            loss_and_gradients(iter(()), 1, 0)
