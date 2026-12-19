import unittest
from math import inf, log

from nlp.bigram_model import BigramModel, END


class BigramTests(unittest.TestCase):
    def test_conditional_probabilities_and_normalization(self):
        model = BigramModel(["I like NLP", "I like Python", "I study NLP"])
        self.assertEqual(model.predict("I"), [("like", 2 / 3), ("study", 1 / 3)])
        self.assertEqual(model.predict("I LIKE!"), [("nlp", 0.5), ("python", 0.5)])
        self.assertAlmostEqual(sum(p for _, p in model.predict("I")), 1)

    def test_sentence_boundaries_and_unseen_tokens(self):
        model = BigramModel(["a b", "c a", "", "!!!"])
        self.assertEqual(model.predict(""), [("a", 0.5), ("c", 0.5)])
        self.assertEqual(model.predict("b"), [(END, 1.0)])
        self.assertEqual(model.predict("a"), [(END, 0.5), ("b", 0.5)])
        self.assertEqual(model.predict("unknown"), [])
        self.assertEqual(BigramModel([]).predict(""), [])

    def test_sentence_log_probability_includes_end(self):
        model = BigramModel(["a b", "a", "a b"])
        self.assertAlmostEqual(model.log_probability("A B!"), log(2 / 3))
        self.assertAlmostEqual(model.log_probability("a"), log(1 / 3))
        self.assertEqual(model.log_probability("b a"), -inf)

    def test_perplexity_weights_by_predicted_token_count(self):
        model = BigramModel(["a b", "a", "a b"])
        expected = ((2 / 3) * (1 / 3)) ** (-1 / 5)
        self.assertAlmostEqual(model.perplexity(["a b", "a", ""]), expected)
        self.assertEqual(model.perplexity(["a c"]), inf)
        with self.assertRaises(ValueError):
            model.perplexity(["", "!!!"])
