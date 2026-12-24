"""Reproducible class-stratified train/test splitting without external libraries."""
from collections import defaultdict
from math import isfinite
from random import Random


def stratified_indices(labels, test_fraction=0.25, seed=42):
    """Return disjoint train/test indices with every class in both sets.

    Allocate the nearest test count within each class, clamped to keep at
    least one example in both sets. The overall fraction is approximate.
    """
    if not isfinite(test_fraction) or not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[label].append(i)
    if not groups or any(len(indices) < 2 for indices in groups.values()):
        raise ValueError("Every class needs at least two examples")

    rng = Random(seed)
    train, test = [], []
    for indices in groups.values():
        rng.shuffle(indices)
        n_test = max(1, min(len(indices) - 1, int(len(indices) * test_fraction + 0.5)))
        test.extend(indices[:n_test])
        train.extend(indices[n_test:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def stratified_folds(labels, folds=5, seed=42):
    """Return (train, test) index lists for each cross-validation fold.

    Each class needs at least one example per test fold. Shuffle within
    classes, then deal indices round-robin, continuing where the previous
    class ended. This balances total fold sizes as well as class counts.
    Fit preprocessing on the training indices separately in each fold.

    >>> labels = ["a"] * 7 + ["b"] * 4 + ["c"] * 5
    >>> splits = stratified_folds(iter(labels), folds=3, seed=7)
    >>> splits == stratified_folds(labels, folds=3, seed=7)
    True
    >>> sorted(i for _, test in splits for i in test) == list(range(16))
    True
    >>> all(sorted(train + test) == list(range(16)) for train, test in splits)
    True
    >>> [len(test) for _, test in splits]
    [6, 5, 5]
    >>> counts = [[sum(labels[i] == label for i in test) for _, test in splits]
    ...           for label in set(labels)]
    >>> all(min(row) >= 1 and max(row) - min(row) <= 1 for row in counts)
    True
    >>> stratified_folds(["a", "a", "b"], folds=2)
    Traceback (most recent call last):
    ...
    ValueError: Each class needs at least one example per fold
    >>> stratified_folds(labels, folds=1)
    Traceback (most recent call last):
    ...
    ValueError: folds must be an integer of at least two
    """
    if type(folds) is not int or folds < 2:
        raise ValueError("folds must be an integer of at least two")
    groups = defaultdict(list)
    for index, label in enumerate(labels):
        groups[label].append(index)
    if not groups or any(len(group) < folds for group in groups.values()):
        raise ValueError("Each class needs at least one example per fold")

    rng = Random(seed)
    buckets = [[] for _ in range(folds)]
    cursor = 0
    for group in groups.values():
        rng.shuffle(group)
        for index in group:
            buckets[cursor].append(index)
            cursor = (cursor + 1) % folds

    splits = []
    for held_out, bucket in enumerate(buckets):
        train = [i for k, group in enumerate(buckets) if k != held_out for i in group]
        test = bucket.copy()
        rng.shuffle(train)
        rng.shuffle(test)
        splits.append((train, test))
    return splits


if __name__ == "__main__":
    labels = [0] * 8 + [1] * 4 + [2] * 4
    train, test = stratified_indices(labels)
    from collections import Counter
    print("Train:", Counter(labels[i] for i in train))
    print("Test:", Counter(labels[i] for i in test))

    print("Three-fold cross-validation")
    for fold, (train, test) in enumerate(stratified_folds(labels, folds=3), 1):
        print(f"Fold {fold} has {len(train)} training rows and test counts",
              Counter(labels[i] for i in test))
