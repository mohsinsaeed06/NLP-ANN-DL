import unittest

from nlp.text_preprocessing import normalize_text, tokenize


class TextPreprocessingTests(unittest.TestCase):
    def test_empty_and_whitespace_input(self):
        for text in ("", " \t\n "):
            with self.subTest(text=text):
                self.assertEqual(normalize_text(text), "")
                self.assertEqual(tokenize(text), [])

    def test_capitalization_and_whitespace(self):
        self.assertEqual(
            normalize_text("  NLP\tAND\nDeep   Learning  "),
            "nlp and deep learning",
        )

    def test_preserves_negations(self):
        self.assertEqual(
            tokenize("Nahi, this is NOT easy. No shortcuts!"),
            ["nahi", "this", "is", "not", "easy", "no", "shortcuts"],
        )

    def test_straight_and_curly_apostrophes(self):
        self.assertEqual(
            tokenize("Don't stop. I don’t think it’s finished."),
            ["don't", "stop", "i", "don't", "think", "it's", "finished"],
        )

    def test_unicode_and_compatibility_characters(self):
        self.assertEqual(
            tokenize("Café cafe\u0301 Straße ＮＬＰ اردو"),
            ["café", "café", "strasse", "nlp", "اردو"],
        )

    def test_punctuation_quotes_and_numbers(self):
        self.assertEqual(
            tokenize("'Nahi' --don't-- 8-bit, model_v2! 😀"),
            ["nahi", "don't", "8", "bit", "model", "v2"],
        )

    def test_roman_urdu_spelling_is_not_guessed(self):
        self.assertEqual(tokenize("nhi NAHI"), ["nhi", "nahi"])


if __name__ == "__main__":
    unittest.main()
