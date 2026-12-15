import unittest

from ann.evaluation import binary_metrics


class EvaluationTests(unittest.TestCase):
    def test_confusion_counts_and_metrics(self):
        result = binary_metrics([1, 1, 1, 0, 0, 0], [1, 0, 1, 0, 0, 1])
        self.assertEqual([result[k] for k in ("tp", "fp", "tn", "fn")], [2, 1, 2, 1])
        for metric in ("accuracy", "precision", "recall", "f1"):
            self.assertAlmostEqual(result[metric], 2 / 3)

    def test_accuracy_can_hide_missed_positives(self):
        result = binary_metrics([0] * 9 + [1], [0] * 10)
        self.assertEqual(result["accuracy"], 0.9)
        for metric in ("precision", "recall", "f1"):
            self.assertEqual(result[metric], 0.0)

    def test_perfect_and_all_negative_predictions(self):
        self.assertEqual(binary_metrics([0, 1], [0, 1])["f1"], 1.0)
        self.assertEqual(binary_metrics([0], [0])["f1"], 0.0)

    def test_rejects_invalid_input(self):
        for actual, predicted in [([], []), ([0], [0, 1]), ([2], [1]), ([1], [2])]:
            with self.subTest(actual=actual, predicted=predicted), self.assertRaises(ValueError):
                binary_metrics(actual, predicted)
