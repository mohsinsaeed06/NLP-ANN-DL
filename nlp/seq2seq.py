"""A small sequence-to-sequence RNN with explicit teacher forcing.

Run with python -m nlp.seq2seq. The supplied demonstration weights
encode the sign of a short signal and emit a yes/no answer followed by
an end token. No parameters are trained in this example.
"""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

from ann.recurrent import affine, encode, rnn_step
from ann.softmax_loss import softmax_cross_entropy
from nlp.attention import as_matrix, scaled_dot_product_attention


def _check_output_width(logits, vocabulary):
    if len(logits) != len(vocabulary):
        raise ValueError("Provide one output logit per vocabulary token")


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

    def advance(self, token, previous):
        if token not in self.embeddings:
            raise ValueError(f"Missing input embedding for {token!r}")
        return rnn_step(self.embeddings[token], previous, self.recurrent)

    def project(self, features):
        logits = affine(features, *self.readout)
        _check_output_width(logits, self.vocabulary)
        return logits

    def step(self, token, previous):
        hidden = self.advance(token, previous)
        return hidden, self.project(hidden)


@dataclass
class AttentiveDecoder(Decoder):
    """Attend to encoder states before predicting a token.

    The current hidden state queries all allowed source positions.
    The readout sees [hidden, context]. Only hidden feeds the next step.
    """

    memory: list[list[float]]
    allowed: list[bool] | None = None

    def __post_init__(self):
        super().__post_init__()
        self.memory = as_matrix(self.memory)
        if self.allowed is not None:
            self.allowed = list(self.allowed)

    def step_with_attention(self, token, previous):
        """Return the new state, token logits and source alignment.

        >>> states = encode_signal([0.2, -1])
        >>> decoder = with_attention(states, [True, False])
        >>> h, scores, weights = decoder.step_with_attention("<bos>", [0, 0])
        >>> weights
        [1.0, 0.0]
        >>> scores[0] > scores[1]
        True
        >>> with_attention(states).step_with_attention("<bos>", [0, 0])[2]
        [0.5, 0.5]
        """
        hidden = self.advance(token, previous)
        mask = None if self.allowed is None else [self.allowed]
        contexts, weights = scaled_dot_product_attention(
            [hidden], self.memory, self.memory, mask
        )
        logits = self.project(hidden + contexts[0])
        return hidden, logits, weights[0]

    def step(self, token, previous):
        hidden, logits, _ = self.step_with_attention(token, previous)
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
        # A custom decoder may return an iterator and bypass Decoder.project.
        logits = list(logits)
        _check_output_width(logits, decoder.vocabulary)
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


def with_attention(states, allowed=None):
    """Build an attention decoder with its own editable copy of the demo weights."""
    return AttentiveDecoder(
        vocabulary=DEMO.vocabulary,
        embeddings=deepcopy(DEMO.embeddings),
        recurrent=deepcopy(DEMO.recurrent),
        readout=([[1, 0, 1, 0], [-1, 0, -1, 0], [0, 3, 0, 0]], [0, 0, 0]),
        memory=states,
        allowed=allowed,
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
    decoder = with_attention(states)
    state = states[-1]
    for given in ("<bos>", "yes"):
        state, logits, weights = decoder.step_with_attention(given, state)
        print("Source weights after", given, [round(w, 4) for w in weights])
