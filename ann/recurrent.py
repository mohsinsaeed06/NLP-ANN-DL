"""Trace a vector RNN one token at a time with supplied weights.

Each row of the weight matrix produces one output feature. Its columns
correspond to the current input followed by the previous hidden state.
Run with python -m ann.recurrent.
"""

from math import isfinite, tanh


def vector(values):
    """Copy a nonempty vector of finite values."""
    values = list(values)
    if not values or not all(isfinite(x) for x in values):
        raise ValueError("Expected a nonempty vector of finite numbers")
    return values


def affine(inputs, weights, bias):
    """Compute W @ inputs + bias with one bias per output unit.

    >>> affine([2, 3], [[1, -1], [0, 2]], [0.5, -1])
    [-0.5, 5]
    >>> affine([2], [[1, -1]], [0])
    Traceback (most recent call last):
    ...
    ValueError: Each weight row must match the input width
    """
    inputs, bias = vector(inputs), vector(bias)
    rows = [vector(row) for row in weights]
    if len(rows) != len(bias):
        raise ValueError("Expected one bias per weight row")
    if any(len(row) != len(inputs) for row in rows):
        raise ValueError("Each weight row must match the input width")
    return vector(sum(w * x for w, x in zip(row, inputs)) + b
                  for row, b in zip(rows, bias))


def recurrent_input(x, previous, parameters):
    """Project [x, previous] to a vector the size of the hidden state."""
    x, previous = vector(x), vector(previous)
    result = affine(x + previous, *parameters)
    if len(result) != len(previous):
        raise ValueError("Output width must match hidden state width")
    return result


def rnn_step(x, previous, parameters):
    """Apply the tanh activation to each unit's preactivation.

    >>> rnn_step([2], [0.5], ([[1, -2]], [0])) == [tanh(1)]
    True
    """
    return [tanh(v) for v in recurrent_input(x, previous, parameters)]


def encode(sequence, initial, parameters):
    """Return one hidden vector per source token, excluding the initial state.

    >>> states = encode([[1], [0]], [0, 0], ([[1, 0, 0], [0, 1, 0]], [0, 0]))
    >>> states == [[tanh(1), 0], [0, tanh(tanh(1))]]
    True
    >>> encode([], [0], ([[1, 1]], [0]))
    Traceback (most recent call last):
    ...
    ValueError: Provide at least one input vector
    """
    weights, bias = parameters
    parameters = ([list(row) for row in weights], list(bias))
    state = vector(initial)
    states = []
    for x in sequence:
        state = rnn_step(x, state, parameters)
        states.append(state)
    if not states:
        raise ValueError("Provide at least one input vector")
    return states


if __name__ == "__main__":
    words = "the phone looks good".split()
    embeddings = [[0.1, 0], [0.8, 0.2], [0.2, 0.4], [0.1, 1]]
    weights = [[0.6, -0.2, 0.5, 0.1], [-0.1, 0.7, 0.2, 0.4]]
    states = encode(embeddings, [0, 0], (weights, [0, 0]))
    for word, state in zip(words, states):
        print(f"{word:5}  h = {[round(v, 4) for v in state]}")
