import unittest
from unittest.mock import Mock

from ann.gradient_check import numerical_gradient


class NumericalGradientTests(unittest.TestCase):
    def test_rejects_unresolved_steps_before_evaluating_loss(self):
        # Only subtraction moves 1.0, only addition moves -1.0,
        # and neither operation moves 2.0.
        for value in (1.0, -1.0, 2.0):
            with self.subTest(value=value):
                parameters = [value]
                loss = Mock(return_value=0.0)
                with self.assertRaisesRegex(ValueError, "too small"):
                    numerical_gradient(loss, parameters, step=2.0 ** -53)
                loss.assert_not_called()
                self.assertEqual(parameters, [value])

    def test_larger_step_recovers_zero_at_minimum(self):
        h = 2.0 ** -53
        parameters = [1.0]

        def loss(p):
            return (p[0] - 1.0) ** 2 / h

        self.assertEqual(numerical_gradient(loss, parameters, step=2 * h), [0.0])
        self.assertEqual(parameters, [1.0])

    def test_rejects_infinite_width_between_finite_points(self):
        with self.assertRaises(ValueError):
            numerical_gradient(lambda p: 0.0, [0.0], step=1e308)
