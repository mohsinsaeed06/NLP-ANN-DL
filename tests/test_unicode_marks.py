import unittest
from nlp.text_preprocessing import tokenize
from nlp.word_counts import word_counts


class UnicodeMarkTests(unittest.TestCase):
    def test_casefold_adds_mark(self):
        self.assertEqual(tokenize("\u0130stanbul"), ["i\u0307stanbul"])

    def test_urdu_marks_and_counts(self):
        word = "\u0627\u064f\u0631\u062f\u064f\u0648"
        self.assertEqual(tokenize(word + "!"), [word])
        self.assertEqual(word_counts(word + " " + word), {word: 2})

    def test_unattached_marks_and_apostrophes(self):
        self.assertEqual(tokenize("\u0307don't, 'Nahi' a''b"), ["don't", "nahi", "a", "b"])
        self.assertEqual(tokenize("i\u0307'de"), ["i\u0307'de"])
