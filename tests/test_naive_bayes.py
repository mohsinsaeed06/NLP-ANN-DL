import unittest
from math import log

from nlp.naive_bayes import NaiveBayes


class NaiveBayesTests(unittest.TestCase):
    def test_laplace_smoothing_and_repeated_words(self):
        model = NaiveBayes([("cat cat", "a"), ("dog", "b")])
        scores = model.log_scores("CAT cat")
        self.assertAlmostEqual(scores["a"], log(0.5) + 2 * log(3 / 4))
        self.assertAlmostEqual(scores["b"], log(0.5) + 2 * log(1 / 3))
        self.assertEqual(model.predict("cat"), "a")
        self.assertEqual(model.predict("dog"), "b")

    def test_unknown_words_use_class_prior(self):
        model = NaiveBayes([("cat", "a"), ("dog", "b"), ("dog fish", "b")])
        self.assertEqual(model.predict("unknown"), "b")
        self.assertEqual(model.log_scores("cat unknown"), model.log_scores("cat"))
        self.assertEqual(model.predict("!!!"), "b")

    def test_invalid_training_data(self):
        for samples in ([], [("cat", "a")], [("", "a"), ("", "b")],
                        [("cat", ""), ("dog", "b")]):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                NaiveBayes(samples)
