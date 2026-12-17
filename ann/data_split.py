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


if __name__ == "__main__":
    labels = [0] * 8 + [1] * 4 + [2] * 4
    train, test = stratified_indices(labels)
    from collections import Counter
    print("Train:", Counter(labels[i] for i in train))
    print("Test:", Counter(labels[i] for i in test))
