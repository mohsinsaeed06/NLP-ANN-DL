import unittest

from nlp.word_counts import word_counts


class WordCountTests(unittest.TestCase):
    def test_repeated_words_ignore_case_and_punctuation(self):
        self.assertEqual(word_counts("NLP, nlp! ANN."), {"nlp": 2, "ann": 1})

    def test_contractions_and_negation(self):
        self.assertEqual(word_counts("Don't stop. Don’t quit. Nahi!"),
                         {"don't": 2, "stop": 1, "quit": 1, "nahi": 1})

    def test_empty_input(self):
        for text in ("", "  ", "!!!"):
            with self.subTest(text=text):
                self.assertEqual(word_counts(text), {})

    def test_unicode_normalization(self):
        self.assertEqual(word_counts("Café cafe\u0301"), {"café": 2})


if __name__ == "__main__":
    unittest.main()
