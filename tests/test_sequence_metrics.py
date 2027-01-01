"""Regression tests for token edit distance and word error rate."""

import unittest

from nlp.sequence_metrics import edit_distance, sequence_metrics


class EditDistanceTests(unittest.TestCase):
    def test_matching_ends_never_overlap(self):
        cases = [
            ([], [], 0),
            ([], ["x", "y"], 2),
            (["a", "a"], ["a", "a"], 0),
            (["a", "a"], ["a", "a", "a"], 1),
            (["a", "b"], ["a", "x", "y", "b"], 2),
            (["a", "x", "b"], ["a", "y", "z", "b"], 2),
        ]
        for left, right, distance in cases:
            with self.subTest(left=left, right=right):
                self.assertEqual(edit_distance(iter(left), iter(right)), distance)
                self.assertEqual(edit_distance(right, left), distance)

    def test_one_substitution_skips_shared_context(self):
        class Token:
            comparisons = 0

            def __eq__(self, other):
                Token.comparisons += 1
                return self is other

        reference = [Token() for _ in range(201)]
        prediction = reference.copy()
        prediction[100] = Token()
        self.assertEqual(edit_distance(reference, prediction), 1)
        self.assertLess(Token.comparisons, 2 * len(reference))

    def test_word_error_rate_uses_full_reference_length(self):
        rows = [["a", "b", "c"], ["x", "y"]]
        report = sequence_metrics(rows, [["a", "c"], ["x", "y"]])
        self.assertEqual(report["reference_words"], 5)
        self.assertEqual(report["edits"], 1)
        self.assertEqual(report["wer"], 0.2)
        self.assertEqual(report["exact_match"], 0.5)
