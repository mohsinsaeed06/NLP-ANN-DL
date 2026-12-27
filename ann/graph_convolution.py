"""Trace a graph convolution using only the Python standard library.

Run with python -m ann.graph_convolution.
Test with python -m doctest ann/graph_convolution.py.
"""

from math import isfinite, sqrt

from ann.activations import relu


def propagation_matrix(size, edges, normalization="row"):
    """Build a dense matrix for a small undirected, unweighted graph.

    Every node includes itself once. Repeated and reversed edges have
    no extra weight. Row normalization averages neighboring features.
    Symmetric normalization divides each edge by sqrt(degree_i * degree_j).

    >>> edges = [(0, 1), (1, 0), (0, 2), (0, 0)]
    >>> matrix = propagation_matrix(4, edges)
    >>> matrix[0] == [1/3, 1/3, 1/3, 0] and matrix[3] == [0, 0, 0, 1]
    True
    >>> symmetric = propagation_matrix(4, edges, "symmetric")
    >>> symmetric[0][1] == symmetric[1][0] == 1 / sqrt(6)
    True
    >>> propagation_matrix(3, [(-1, 1)])
    Traceback (most recent call last):
    ...
    ValueError: Each endpoint must be a valid node index
    """
    if type(size) is not int or size < 1:
        raise ValueError("Use a positive integer node count")
    if normalization not in ("row", "symmetric"):
        raise ValueError("Choose row or symmetric normalization")
    neighbors = [{i} for i in range(size)]
    for i, j in edges:
        if any(type(node) is not int or not 0 <= node < size for node in (i, j)):
            raise ValueError("Each endpoint must be a valid node index")
        neighbors[i].add(j)
        neighbors[j].add(i)

    degrees = [len(group) for group in neighbors]
    matrix = [[0.0] * size for _ in range(size)]
    for i, group in enumerate(neighbors):
        for j in group:
            divisor = degrees[i]
            if normalization == "symmetric":
                divisor = sqrt(degrees[i] * degrees[j])
            matrix[i][j] = 1 / divisor
    return matrix


def _matrix(rows):
    rows = [list(row) for row in rows]
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Expected a nonempty rectangular matrix")
    if not all(isfinite(x) for row in rows for x in row):
        raise ValueError("Matrix entries must be finite")
    return rows


def _multiply(left, right):
    if len(left[0]) != len(right):
        raise ValueError("Feature width must match the number of weight rows")
    columns = list(zip(*right))
    return _matrix([[sum(a * b for a, b in zip(row, column)) for column in columns]
                    for row in left])


def graph_convolution(features, edges, weights, normalization="row"):
    """Return the propagation matrix, aggregated features and ReLU output.

    The rows of X are nodes. W maps input features to output features.
    The computation is ReLU((P X) W), with no bias or learned parameters
    beyond the supplied weights.

    >>> x = [[1, 2], [3, 4], [5, 6]]
    >>> p, aggregated, output = graph_convolution(x, [(0, 1), (0, 2)], [[1, -1], [1, 0]])
    >>> [[round(v, 6) for v in row] for row in aggregated]
    [[3.0, 4.0], [2.0, 3.0], [3.0, 4.0]]
    >>> [[round(v, 6) for v in row] for row in output]
    [[7.0, 0.0], [5.0, 0.0], [7.0, 0.0]]
    >>> graph_convolution([[2, 3]], [], [[1], [2]])[2]
    [[8.0]]
    >>> graph_convolution([[2, 3]], [], [[1]])
    Traceback (most recent call last):
    ...
    ValueError: Feature width must match the number of weight rows
    """
    features, weights = _matrix(features), _matrix(weights)
    matrix = propagation_matrix(len(features), edges, normalization)
    aggregated = _multiply(matrix, features)
    scores = _multiply(aggregated, weights)
    output = [[relu(value) for value in row] for row in scores]
    return matrix, aggregated, output


if __name__ == "__main__":
    x = [[1, 2], [3, 4], [5, 6]]
    edges = [(0, 1), (0, 2)]
    weights = [[1, -1], [1, 0]]
    for mode in ("row", "symmetric"):
        print(mode.upper())
        matrices = graph_convolution(x, edges, weights, mode)
        for name, rows in zip(("P", "P X", "ReLU((P X) W)"), matrices):
            print(name)
            for row in rows:
                print("  ", [round(x, 4) for x in row])
