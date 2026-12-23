"""A small sequence-to-sequence RNN with explicit teacher forcing.

Run with python -m nlp.seq2seq. The supplied demonstration weights
encode the sign of a short signal and emit a yes/no answer followed by
an end token. No parameters are trained in this example.
"""

from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

from ann.recurrent import affine, encode, rnn_step
from ann.softmax_loss import softmax_cross_entropy


@dataclass
class Decoder:
    """One recurrent layer and a linear readout in vocabulary order."""

    vocabulary: tuple[str, ...]
    embeddings: dict[str, list[float]]
    recurrent: tuple
    readout: tuple

    def __post_init__(self):
        if len(self.vocabulary) < 2 or len(set(self.vocabulary)) != len(self.vocabulary):
            raise ValueError("Provide at least two distinct output tokens")

    def step(self, token, previous):
        if token not in self.embeddings:
            raise ValueError(f"Missing input embedding for {token!r}")
        hidden = rnn_step(self.embeddings[token], previous, self.recurrent)
        logits = affine(hidden, *self.readout)
        if len(logits) != len(self.vocabulary):
            raise ValueError("Provide one output logit per vocabulary token")
        return hidden, logits


class Prediction(NamedTuple):
    given: str
    target: str
    probabilities: list[float]
    loss: float


def teacher_forcing(decoder, initial, targets, start="<bos>"):
    """Use the preceding reference token at each step. Include EOS in targets.

    >>> state = encode_signal([0.2, 1])[-1]
    >>> trace, loss = teacher_forcing(DEMO, state, ["no", "<eos>"])
    >>> [row.given for row in trace]
    ['<bos>', 'no']
    >>> trace[0].probabilities[0] > trace[0].probabilities[1]
    True
    >>> loss > teacher_forcing(DEMO, state, ["yes", "<eos>"])[1]
    True
    >>> teacher_forcing(DEMO, state, [])
    Traceback (most recent call last):
    ...
    ValueError: Provide at least one target
    """
    state, token, trace = initial, start, []
    for target in targets:
        if target not in decoder.vocabulary:
            raise ValueError(f"Unknown target {target!r}")
        state, logits = decoder.step(token, state)
        index = decoder.vocabulary.index(target)
        probabilities, loss, _ = softmax_cross_entropy(logits, index)
        if not isfinite(loss):
            raise ValueError("Nonfinite token loss")
        trace.append(Prediction(token, target, probabilities, loss))
        token = target
    if not trace:
        raise ValueError("Provide at least one target")
    return trace, sum(row.loss / len(trace) for row in trace)


def encode_signal(values):
    """Store a running signal in the first unit. Reserve the second for EOS."""
    parameters = ([[1, 0.5, 0], [0, 0, 0]], [0, 0])
    return encode(([value] for value in values), [0, 0], parameters)


DEMO = Decoder(
    vocabulary=("yes", "no", "<eos>"),
    embeddings={"<bos>": [0], "yes": [1], "no": [1]},
    recurrent=([[0, 1, 0], [1, 0, 0]], [0, 0]),
    readout=([[2, 0], [-2, 0], [0, 3]], [0, 0, 0]),
)


if __name__ == "__main__":
    states = encode_signal([0.2, 1])
    print("Encoder states", states)
    trace, loss = teacher_forcing(DEMO, states[-1], ["yes", "<eos>"])
    print("Output order", DEMO.vocabulary)
    for row in trace:
        print(row.given, "->", row.target, [round(p, 4) for p in row.probabilities],
              f"loss={row.loss:.4f}")
    print(f"Mean cross-entropy = {loss:.4f}")
