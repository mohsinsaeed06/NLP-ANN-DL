"""Multi-head attention with separate query, key and value projections.

Each head projects the input tokens into a smaller representation,
computes scaled dot-product attention, and returns a context vector.
Concatenate the heads and apply the output projection. This is a forward
pass with supplied weights, not a trained Transformer.
Run: python -m nlp.multihead_attention
Test: python -m doctest nlp/multihead_attention.py
"""

from nlp.attention import as_matrix, scaled_dot_product_attention


def project(tokens, weights):
    """Multiply a token matrix by an input-width-by-output-width matrix.

    >>> project([[1, 2]], [[1, 0], [0, 2]])
    [[1, 4]]
    >>> project([[1, 2]], [[3]])
    Traceback (most recent call last):
    ...
    ValueError: Projection input width must match token width
    """
    tokens, weights = map(as_matrix, (tokens, weights))
    if len(tokens[0]) != len(weights):
        raise ValueError("Projection input width must match token width")
    columns = list(zip(*weights))
    return as_matrix([[sum(x * w for x, w in zip(row, col))
                       for col in columns] for row in tokens])


def multihead_attention(queries, keys, values, heads, output_weights, mask=None):
    """Return output rows plus a separate attention weight matrix per head.

    Heads are triples (Wq, Wk, Wv). All heads must have equal key and
    value widths, but source and query sequence lengths may differ.

    >>> heads = [([[1], [0]], [[1], [0]], [[1], [0]]),
    ...          ([[0], [1]], [[0], [1]], [[0], [1]])]
    >>> tokens = [[1, 0], [0, 1]]
    >>> out, weights = multihead_attention([[1, 0]], tokens, tokens, heads, [[1, 0], [0, 1]])
    >>> [round(v, 4) for v in out[0]]
    [0.7311, 0.5]
    >>> len(weights), weights[1]
    (2, [[0.5, 0.5]])
    >>> out, weights = multihead_attention([[1, 0]], tokens, tokens, heads, [[1], [2]], [[False, True]])
    >>> out, [head[0] for head in weights]
    ([[2.0]], [[0.0, 1.0], [0.0, 1.0]])
    >>> multihead_attention(tokens, tokens, tokens, [], [[1]])
    Traceback (most recent call last):
    ...
    ValueError: Provide at least one attention head
    """
    queries, keys, values = map(as_matrix, (queries, keys, values))
    heads = list(heads)
    if not heads:
        raise ValueError("Provide at least one attention head")
    if mask is not None:
        mask = [list(row) for row in mask]
    combined = [[] for _ in queries]
    all_weights = []
    widths = None
    for wq, wk, wv in heads:
        q, k, v = project(queries, wq), project(keys, wk), project(values, wv)
        current_widths = (len(k[0]), len(v[0]))
        if widths is not None and current_widths != widths:
            raise ValueError("All heads must share key and value widths")
        widths = current_widths
        context, weights = scaled_dot_product_attention(q, k, v, mask)
        for row, head_row in zip(combined, context):
            row.extend(head_row)
        all_weights.append(weights)
    return project(combined, output_weights), all_weights


if __name__ == "__main__":
    tokens = [[1, 0], [0, 1]]
    first = [[1], [0]]
    second = [[0], [1]]
    heads = [(first, first, first), (second, second, second)]
    output, weights = multihead_attention(tokens, tokens, tokens, heads, [[1, 0], [0, 1]])
    for i, head in enumerate(weights):
        print(f"Head {i + 1}:", [[round(w, 4) for w in row] for row in head])
    print("Combined output:", [[round(v, 4) for v in row] for row in output])
