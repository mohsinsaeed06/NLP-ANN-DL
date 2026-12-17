import unittest

from ann.evaluation import binary_metrics, multiclass_metrics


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


class MulticlassEvaluationTests(unittest.TestCase):
    def test_matrix_and_per_class_metrics(self):
        result = multiclass_metrics([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 0, 2], 3)
        self.assertEqual(result["confusion_matrix"], [[1, 1, 0], [0, 2, 0], [1, 0, 1]])
        self.assertAlmostEqual(result["accuracy"], 4 / 6)
        self.assertEqual(result["per_class"][0], {
            "precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2})
        self.assertAlmostEqual(result["per_class"][1]["precision"], 2 / 3)
        self.assertEqual(result["per_class"][1]["recall"], 1.0)
        self.assertAlmostEqual(result["per_class"][2]["f1"], 2 / 3)
        self.assertAlmostEqual(result["macro_f1"], (0.5 + 0.8 + 2 / 3) / 3)

    def test_absent_and_unpredicted_classes(self):
        result = multiclass_metrics([0, 1, 1], [0, 0, 0], 3)
        self.assertEqual(result["per_class"][2], {
            "precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0})
        self.assertEqual(result["per_class"][1]["recall"], 0.0)
        self.assertAlmostEqual(result["macro_f1"], 0.5 / 3)

    def test_binary_positive_class_matches_existing_metrics(self):
        actual, predicted = [0, 0, 1, 1], [0, 1, 1, 1]
        binary = binary_metrics(actual, predicted)
        multi = multiclass_metrics(iter(actual), iter(predicted), 2)
        for metric in ("precision", "recall", "f1"):
            self.assertEqual(multi["per_class"][1][metric], binary[metric])
        self.assertEqual(multi["accuracy"], binary["accuracy"])

    def test_invalid_input(self):
        for a, p, n in [([], [], 3), ([0], [0, 1], 3), ([3], [0], 3),
                        ([0], [-1], 3), ([0.0], [0], 3), ([True], [0], 3),
                        ([0], [0], 1), ([0], [0], 2.5)]:
            with self.subTest(actual=a, predicted=p, n_classes=n), self.assertRaises(ValueError):
                multiclass_metrics(a, p, n)


    def test_weighted_f1_uses_true_class_support(self):
        result = multiclass_metrics([0, 0, 0, 0, 1, 2], [0] * 6, 3)
        self.assertAlmostEqual(result["macro_f1"], 0.8 / 3)
        self.assertAlmostEqual(result["weighted_f1"], 0.8 * 4 / 6)
        self.assertAlmostEqual(result["accuracy"], 4 / 6)

    def test_absent_class_has_no_weight(self):
        result = multiclass_metrics([0, 1], [0, 1], 3)
        self.assertAlmostEqual(result["macro_f1"], 2 / 3)
        self.assertEqual(result["weighted_f1"], 1.0)
