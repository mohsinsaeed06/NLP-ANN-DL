import unittest
from math import log

from nlp.naive_bayes import NaiveBayes, evaluate_holdout
from nlp.text_preprocessing import tokenize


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


    def test_holdout_excludes_test_only_words_from_vocabulary(self):
        samples = [("cat alpha", "a"), ("cat beta", "a"),
                   ("dog gamma", "b"), ("dog delta", "b")]
        model, report = evaluate_holdout(samples, test_fraction=0.5, seed=7)
        train, test = report["train_indices"], report["test_indices"]
        self.assertEqual(sorted(train + test), list(range(len(samples))))
        for i in test:
            unique_word = samples[i][0].split()[1]
            self.assertNotIn(unique_word, model.vocabulary)
        for i in train:
            self.assertIn(samples[i][0].split()[1], model.vocabulary)
        self.assertEqual(report["labels"], ["a", "b"])
        self.assertEqual(report["confusion_matrix"], [[1, 0], [0, 1]])
        self.assertEqual(report["accuracy"], 1.0)

    def test_holdout_groups_normalized_duplicates(self):
        samples = [("Team wins!", "sports"), ("team wins", "sports"),
                   ("football goal", "sports"), ("Python code!", "tech"),
                   ("python code", "tech"), ("neural network", "tech")]
        for seed in range(10):
            model, report = evaluate_holdout(samples, test_fraction=0.5, seed=seed)
            train, test = report["train_indices"], report["test_indices"]
            self.assertEqual(sorted(train + test), list(range(len(samples))))
            self.assertEqual({samples[i][1] for i in train}, {"sports", "tech"})
            self.assertEqual({samples[i][1] for i in test}, {"sports", "tech"})
            train_tokens = {tuple(tokenize(samples[i][0])) for i in train}
            test_tokens = {tuple(tokenize(samples[i][0])) for i in test}
            self.assertTrue(train_tokens.isdisjoint(test_tokens))
            self.assertEqual(model.vocabulary,
                             {word for tokens in train_tokens for word in tokens})
            _, repeated = evaluate_holdout(samples, test_fraction=0.5, seed=seed)
            self.assertEqual(report, repeated)

    def test_holdout_rejects_insufficient_distinct_documents(self):
        samples = [("Team wins!", "sports"), ("team wins", "sports"),
                   ("python code", "tech"), ("Python code!", "tech")]
        with self.assertRaisesRegex(ValueError, "two distinct normalized documents"):
            evaluate_holdout(samples)

    def test_holdout_rejects_conflicting_duplicate_labels(self):
        samples = [("Same text!", "a"), ("same text", "b"),
                   ("cat", "a"), ("dog", "b")]
        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            evaluate_holdout(samples)
