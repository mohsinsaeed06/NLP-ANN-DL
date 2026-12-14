import unittest
from nlp.note_search import search


class NoteSearchTests(unittest.TestCase):
    def test_rank_and_score(self):
        results = search(["cat dog", "cat", "fish"], "CAT!")
        self.assertEqual([i for i, _ in results], [1, 0])
        self.assertAlmostEqual(results[0][1], 1.0)
        self.assertAlmostEqual(results[1][1], 2 ** -0.5)

    def test_empty_or_unmatched(self):
        self.assertEqual(search(["cat"], "!!!"), [])
        self.assertEqual(search(["cat", ""], "dog"), [])

    def test_ties_keep_original_order(self):
        self.assertEqual(search(["cat", "cat cat"], "cat"), [(0, 1.0), (1, 1.0)])

    def test_query_repetition_changes_rank(self):
        self.assertEqual(search(["cat dog dog", "cat cat dog"], "cat cat dog")[0][0], 1)
