"""Scaled dot-product attention for self-attention and cross-attention.

Rows of Q, K and V represent query, key and value tokens. Q and K share
a feature width; K and V share a token count. Query length can differ
from key length, as in encoder-decoder cross-attention.
Run: python -m nlp.attention
Test: python -m doctest nlp/attention.py
"""

from math import exp, isfinite, sqrt


def as_matrix(rows):
    """Copy a nonempty, rectangular matrix of finite numbers."""
    rows = [list(row) for row in rows]
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Expected a nonempty rectangular matrix")
    if not all(isfinite(value) for row in rows for value in row):
        raise ValueError("Matrix entries must be finite")
    return rows


def causal_mask(length):
    """Allow each decoder position to attend only to itself and its past.

    >>> causal_mask(3)
    [[True, False, False], [True, True, False], [True, True, True]]
    """
    if type(length) is not int or length < 1:
        raise ValueError("length must be a positive integer")
    return [[j <= i for j in range(length)] for i in range(length)]


def scaled_dot_product_attention(queries, keys, values, mask=None):
    """Return (output rows, attention weights), with True allowing a key.

    >>> output, weights = scaled_dot_product_attention([[0, 0]], [[1, 0], [0, 1]], [[2], [6]])
    >>> output, weights
    ([[4.0]], [[0.5, 0.5]])
    >>> output, weights = scaled_dot_product_attention([[1, 0], [0, 1]], [[1, 0], [0, 1]], [[2], [6]], causal_mask(2))
    >>> output[0], weights[0]
    ([2.0], [1.0, 0.0])
    >>> round(sum(weights[1]), 10)
    1.0
    >>> scaled_dot_product_attention([[1]], [[2]], [[3]], [[False]])
    Traceback (most recent call last):
    ...
    ValueError: Every query needs at least one allowed key
    >>> scaled_dot_product_attention([[1, 2]], [[3]], [[4]])
    Traceback (most recent call last):
    ...
    ValueError: Q and K widths must match; K and V lengths must match
    """
    queries, keys, values = map(as_matrix, (queries, keys, values))
    if len(queries[0]) != len(keys[0]) or len(keys) != len(values):
        raise ValueError("Q and K widths must match; K and V lengths must match")
    if mask is None:
        mask = [[True] * len(keys) for _ in queries]
    else:
        mask = [list(row) for row in mask]
        if len(mask) != len(queries) or any(len(row) != len(keys) for row in mask):
            raise ValueError("Mask shape must be (query length, key length)")
        if any(type(item) is not bool for row in mask for item in row):
            raise ValueError("Mask entries must be booleans")
    scale = sqrt(len(keys[0]))
    outputs, weights = [], []
    for query, allowed in zip(queries, mask):
        scores = [sum(q * k for q, k in zip(query, key)) / scale if use else None
                  for key, use in zip(keys, allowed)]
        valid = [score for score in scores if score is not None]
        if not valid:
            raise ValueError("Every query needs at least one allowed key")
        if not all(isfinite(score) for score in valid):
            raise ValueError("Nonfinite attention score")
        peak = max(valid)
        unnormalized = [exp(score - peak) if score is not None else 0.0
                        for score in scores]
        total = sum(unnormalized)
        row = [w / total for w in unnormalized]
        output = [sum(w * value[d] for w, value in zip(row, values))
                  for d in range(len(values[0]))]
        if not all(isfinite(v) for v in output):
            raise ValueError("Nonfinite attention output")
        outputs.append(output)
        weights.append(row)
    return outputs, weights


if __name__ == "__main__":
    # One decoder query attends to three encoder tokens.
    keys = [[1, 0], [0, 1], [1, 1]]
    values = [[2, 0], [0, 4], [2, 4]]
    output, weights = scaled_dot_product_attention([[1, 0]], keys, values)
    print("Cross-attention weights:", [round(w, 4) for w in weights[0]])
    print("Context vector:", [round(v, 4) for v in output[0]])
