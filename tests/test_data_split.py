import unittest
from collections import Counter

from ann.data_split import stratified_indices


class DataSplitTests(unittest.TestCase):
    def test_class_proportions_and_disjoint_indices(self):
        labels = [0] * 8 + [1] * 4 + [2] * 4
        train, test = stratified_indices(labels)
        self.assertEqual(sorted(train + test), list(range(len(labels))))
        self.assertFalse(set(train) & set(test))
        self.assertEqual(Counter(labels[i] for i in train), {0: 6, 1: 3, 2: 3})
        self.assertEqual(Counter(labels[i] for i in test), {0: 2, 1: 1, 2: 1})

    def test_reproducible_seed_and_small_class(self):
        labels = [0, 0, 1, 1, 1, 1]
        first = stratified_indices(iter(labels), test_fraction=0.01, seed=7)
        self.assertEqual(first, stratified_indices(labels, 0.01, 7))
        self.assertEqual(Counter(labels[i] for i in first[1]), {0: 1, 1: 1})

    def test_invalid_inputs(self):
        for labels, ratio in [([], 0.5), ([0, 0, 1], 0.5), ([0, 0], 0),
                              ([0, 0], 1), ([0, 0], float("nan"))]:
            with self.subTest(labels=labels, ratio=ratio), self.assertRaises(ValueError):
                stratified_indices(labels, ratio)
