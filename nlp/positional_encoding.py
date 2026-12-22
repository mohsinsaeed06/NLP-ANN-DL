"""Sinusoidal positional encoding for Transformer token embeddings.

Even feature indices use sine and odd indices use cosine. The same
frequency is used by each adjacent sine/cosine pair. No learned parameters
are needed, and positions can start at a nonzero offset.
Run: python -m nlp.positional_encoding
Test: python -m doctest nlp/positional_encoding.py
"""

from math import cos, sin

from nlp.attention import as_matrix


def positional_encoding(length, dimensions, offset=0):
    """Return a length-by-dimensions position matrix.

    >>> positional_encoding(1, 4)
    [[0.0, 1.0, 0.0, 1.0]]
    >>> [round(x, 4) for x in positional_encoding(1, 4, offset=1)[0]]
    [0.8415, 0.5403, 0.01, 1.0]
    >>> positional_encoding(3, 3)[1:] == positional_encoding(2, 3, offset=1)
    True
    >>> positional_encoding(2, 0)
    Traceback (most recent call last):
    ...
    ValueError: length and dimensions must be positive integers
    """
    if any(type(n) is not int or n < 1 for n in (length, dimensions)):
        raise ValueError("length and dimensions must be positive integers")
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a nonnegative integer")
    return [
        [(sin if i % 2 == 0 else cos)(position / 10000 ** (2 * (i // 2) / dimensions))
         for i in range(dimensions)]
        for position in range(offset, offset + length)
    ]


def add_positions(embeddings, offset=0):
    """Add position information without changing the supplied embeddings.

    >>> tokens = [[1, 2], [1, 2]]
    >>> encoded = add_positions(tokens)
    >>> encoded[0]
    [1.0, 3.0]
    >>> encoded[0] != encoded[1]
    True
    >>> tokens
    [[1, 2], [1, 2]]
    """
    embeddings = as_matrix(embeddings)
    positions = positional_encoding(len(embeddings), len(embeddings[0]), offset)
    return [[token + pos for token, pos in zip(row, position)]
            for row, position in zip(embeddings, positions)]


if __name__ == "__main__":
    # Repeated tokens have identical embeddings before positions are added.
    embeddings = [[0.2, -0.1, 0.4, 0.3]] * 3
    for i, row in enumerate(add_positions(embeddings)):
        print(f"Position {i}: {[round(value, 4) for value in row]}")
