import unittest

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
