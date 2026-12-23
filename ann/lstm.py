"""Trace the gates, cell state and hidden state of an LSTM.

Run with python -m ann.lstm. Each gate reads the current input and the
previous hidden state. The cell state has a separate path through time.
"""

from math import tanh
from typing import NamedTuple

from ann.activations import sigmoid
from ann.recurrent import recurrent_input, vector


class LSTMStep(NamedTuple):
    forget: list[float]
    write: list[float]
    output: list[float]
    candidate: list[float]
    cell: list[float]
    hidden: list[float]


def lstm_step(x, previous, cell, *, forget, write, output, candidate):
    """Update the memory, then expose its gated tanh as the hidden state.

    >>> half = ([[0, 0]], [0])
    >>> gates = dict(forget=half, write=half, output=half, candidate=half)
    >>> step = lstm_step([1], [0], [0.8], **gates)
    >>> step.cell, step.hidden == [0.5 * tanh(0.4)]
    ([0.4], True)
    >>> gates["output"] = ([[0, 0]], [-1000])
    >>> step = lstm_step([1], [0], [0.8], **gates)
    >>> step.cell, step.hidden
    ([0.4], [0.0])
    >>> lstm_step([1], [0], [0, 0], **gates)
    Traceback (most recent call last):
    ...
    ValueError: Cell and hidden state widths must agree
    """
    x, previous, cell = vector(x), vector(previous), vector(cell)
    if len(cell) != len(previous):
        raise ValueError("Cell and hidden state widths must agree")

    def gate(parameters):
        return [sigmoid(v) for v in recurrent_input(x, previous, parameters)]

    f, i, o = gate(forget), gate(write), gate(output)
    g = [tanh(v) for v in recurrent_input(x, previous, candidate)]
    memory = vector(keep * old + add * new
                    for keep, old, add, new in zip(f, cell, i, g))
    hidden = [show * tanh(c) for show, c in zip(o, memory)]
    return LSTMStep(f, i, o, g, memory, hidden)


if __name__ == "__main__":
    hidden, cell = [0.0], [0.0]
    for token in [1.0, -0.5, 0.25]:
        step = lstm_step([token], hidden, cell,
                         forget=([[0.1, 0.2]], [1]),
                         write=([[0.5, -0.3]], [0]),
                         output=([[0.4, 0.2]], [0]),
                         candidate=([[0.8, 0.6]], [0]))
        cell, hidden = step.cell, step.hidden
        print(f"x={token:5.2f}  f={step.forget[0]:.4f}  i={step.write[0]:.4f}"
              f"  o={step.output[0]:.4f}  c={cell[0]:.4f}  h={hidden[0]:.4f}")
