"""Inspect a gated recurrent unit with reset applied before projection.

Run with python -m ann.gru. This convention uses z as the fraction
of the previous hidden state to keep.
"""

from math import tanh
from typing import NamedTuple

from ann.activations import sigmoid
from ann.recurrent import recurrent_input, vector


class GRUStep(NamedTuple):
    reset: list[float]
    update: list[float]
    candidate: list[float]
    hidden: list[float]


def gru_step(x, previous, *, reset, update, candidate):
    """Compute r, z, candidate and h from three (weights, bias) pairs.

    With zero gate logits, both gates are 0.5. The candidate sees
    only half the previous state, and the output mixes old and new.

    >>> half = ([[0, 0]], [0])
    >>> step = gru_step([1], [0.4], reset=half, update=half,
    ...                 candidate=([[1, 2]], [0]))
    >>> step.reset, step.update
    ([0.5], [0.5])
    >>> step.candidate == [tanh(1.4)]
    True
    >>> step.hidden == [0.2 + 0.5 * tanh(1.4)]
    True
    >>> keep = ([[0, 0]], [1000])
    >>> gru_step([1], [0.4], reset=half, update=keep, candidate=half).hidden
    [0.4]
    """
    x, previous = vector(x), vector(previous)
    r = [sigmoid(v) for v in recurrent_input(x, previous, reset)]
    z = [sigmoid(v) for v in recurrent_input(x, previous, update)]
    masked = [gate * h for gate, h in zip(r, previous)]
    new = [tanh(v) for v in recurrent_input(x, masked, candidate)]
    hidden = [gate * old + (1 - gate) * value
              for gate, old, value in zip(z, previous, new)]
    return GRUStep(r, z, new, vector(hidden))


if __name__ == "__main__":
    state = [0.0]
    for token in [1.0, -0.5, 0.25]:
        step = gru_step([token], state, reset=([[0.3, 0.4]], [0]),
                        update=([[-0.5, 0.2]], [0.1]),
                        candidate=([[0.8, 0.6]], [0]))
        state = step.hidden
        print(f"x={token:5.2f}  r={step.reset[0]:.4f}  z={step.update[0]:.4f}"
              f"  candidate={step.candidate[0]:.4f}  h={state[0]:.4f}")
