import unittest
from math import log, sqrt
from unittest.mock import Mock

from nlp.note_search import TfidfIndex, search, search_tfidf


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

    def test_proportional_notes_tie_without_rounding_other_scores(self):
        notes = ["a b", "a b a b a b", "a a b"]
        for rank in (search, search_tfidf):
            with self.subTest(rank=rank.__name__):
                results = rank(notes, "a b")
                self.assertEqual([i for i, _ in results], [0, 1, 2])
                self.assertEqual(results[0][1], results[1][1])
                self.assertGreater(results[1][1], results[2][1])

    def test_query_repetition_changes_rank(self):
        self.assertEqual(search(["cat dog dog", "cat cat dog"], "cat cat dog")[0][0], 1)


class TfidfSearchTests(unittest.TestCase):
    def test_rare_word_ranks_ahead_of_common_word(self):
        notes = ["common common", "rare", "common", "common"]
        results = search_tfidf(notes, "common rare")
        self.assertEqual([i for i, _ in results], [1, 0, 2, 3])
        common = 1 + log(5 / 4)
        rare = 1 + log(5 / 2)
        norm = sqrt(common ** 2 + rare ** 2)
        self.assertAlmostEqual(results[0][1], rare / norm)
        self.assertAlmostEqual(results[1][1], common / norm)

    def test_unseen_words_do_not_change_in_vocabulary_scores(self):
        notes = ["cat dog", "", "cat"]
        self.assertEqual(search_tfidf(notes, "cat missing"),
                         search_tfidf(notes, "cat"))
        self.assertEqual(search_tfidf(notes, "missing"), [])
        self.assertEqual(search_tfidf([], "cat"), [])
        self.assertEqual(search_tfidf(notes, "!!!"), [])

    def test_term_frequency_and_ties(self):
        results = search_tfidf(["cat dog", "cat cat dog", "cat cat dog"],
                               "cat cat dog")
        self.assertEqual([i for i, _ in results], [1, 2, 0])
        self.assertAlmostEqual(results[0][1], 1.0)
        self.assertAlmostEqual(results[1][1], 1.0)

    def test_rare_query_skips_unrelated_vectors(self):
        index = TfidfIndex(["other words", "rare"])
        unrelated = Mock(wraps=index._vectors[0])
        index._vectors[0] = unrelated
        self.assertEqual(index.search("rare"), [(1, 1.0)])
        unrelated.get.assert_not_called()

    def test_overlapping_terms_include_each_matching_note_once(self):
        index = TfidfIndex(iter(["blue", "", "red blue", "green", "red"]))
        results = index.search("red blue unknown")
        self.assertEqual([i for i, _ in results], [2, 0, 4])
        self.assertAlmostEqual(results[0][1], 1.0)
        self.assertEqual(index.search("green"), [(3, 1.0)])
        self.assertEqual(index.search("unknown"), [])

    def test_reordering_and_repeating_terms_preserves_weighted_ties(self):
        notes = ["a b b c", "c b a b c b b a", "a b", "a"]
        index = TfidfIndex(notes)
        hits = index.search("b a b c")
        self.assertEqual([i for i, _ in hits[:2]], [0, 1])
        self.assertEqual(hits[0][1], hits[1][1])
        self.assertEqual(hits, index.search("b a b c b a b c unknown"))

    def test_index_supports_repeated_queries_and_one_pass_iterables(self):
        notes = ["cat", "dog dog", "cat dog", ""]
        index = TfidfIndex(iter(notes))
        for query in ("cat", "dog", "cat dog", "unknown", "cat"):
            self.assertEqual(index.search(query), search_tfidf(notes, query))
        self.assertEqual(index.search("cat")[0][0], 0)
        self.assertEqual(index.search("dog")[0][0], 1)

    def test_build_snapshots_original_notes(self):
        notes = ["cat", "dog"]
        index = TfidfIndex(notes)
        notes[0] = "fish"
        self.assertEqual(index.search("fish"), [])
        self.assertEqual(index.search("cat"), [(0, 1.0)])
