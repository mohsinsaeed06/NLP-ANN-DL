"""Greedy and beam decoding for a small recurrent decoder.

Run with python -m nlp.generation. Scores are sums of natural log
probabilities, including the end token when it is produced. There is
no length penalty. Short sequences can therefore rank higher.
"""

from math import exp, isfinite, log1p
from typing import NamedTuple

from nlp.seq2seq import DEMO, encode_signal


class Hypothesis(NamedTuple):
    tokens: tuple[str, ...]
    log_probability: float
    finished: bool


def log_softmax(logits):
    """Calculate log probabilities without taking log of underflowed values.

    Accept a nonempty iterable of finite scores. A difference outside
    float range can still give a log probability of negative infinity.

    >>> log_softmax([1000, -1000])
    [0.0, -2000.0]
    >>> log_softmax(iter([2.0, 1.0])) == log_softmax([2.0, 1.0])
    True
    >>> log_softmax(iter([42.0]))
    [0.0]
    >>> scores = log_softmax([1001.0, 1001.0, 999.0])
    >>> scores[0] == scores[1] and abs(sum(map(exp, scores)) - 1) < 1e-12
    True
    >>> log_softmax([])
    Traceback (most recent call last):
    ...
    ValueError: Expected a nonempty sequence of finite logits
    >>> log_softmax([float("inf"), 0.0])
    Traceback (most recent call last):
    ...
    ValueError: Expected a nonempty sequence of finite logits
    >>> log_softmax([0.0, float("nan")])
    Traceback (most recent call last):
    ...
    ValueError: Expected a nonempty sequence of finite logits
    """
    logits = list(logits)
    if not logits or not all(map(isfinite, logits)):
        raise ValueError("Expected a nonempty sequence of finite logits")
    peak = max(logits)
    shifted = [x - peak for x in logits]
    first_max = logits.index(peak)
    normalizer = log1p(sum(exp(x) for i, x in enumerate(shifted) if i != first_max))
    return [x - normalizer for x in shifted]


def generate(decoder, initial, *, width=1, max_steps=12,
             start="<bos>", end="<eos>"):
    """Return the best retained hypothesis. Width one is greedy search.

    The step method must return a fresh state without mutating its input.
    Completed hypotheses stay in the beam without being expanded again.
    Ties follow vocabulary order. The step limit counts the end token.

    >>> generate(DEMO, encode_signal([0.2, 1])[-1]).tokens
    ('yes', '<eos>')
    >>> generate(DEMO, encode_signal([0.2, -1])[-1], width=2).tokens
    ('no', '<eos>')
    >>> short = generate(DEMO, encode_signal([1])[-1], max_steps=1)
    >>> short.tokens, short.finished
    (('yes',), False)
    >>> generate(DEMO, [0, 0], width=0)
    Traceback (most recent call last):
    ...
    ValueError: width and max_steps must be positive integers
    """
    if any(type(n) is not int or n < 1 for n in (width, max_steps)):
        raise ValueError("width and max_steps must be positive integers")
    if end not in decoder.vocabulary:
        raise ValueError("End token must appear in the vocabulary")
    beam = [(Hypothesis((), 0.0, False), initial)]
    for _ in range(max_steps):
        candidates = []
        for path, state in beam:
            if path.finished:
                candidates.append((path, state))
                continue
            token = path.tokens[-1] if path.tokens else start
            new_state, logits = decoder.step(token, state)
            if len(logits) != len(decoder.vocabulary) or not all(map(isfinite, logits)):
                raise ValueError("Expected one finite logit per output token")
            for word, score in zip(decoder.vocabulary, log_softmax(logits)):
                extension = Hypothesis(path.tokens + (word,),
                                       path.log_probability + score, word == end)
                candidates.append((extension, new_state))
        candidates.sort(key=lambda pair: pair[0].log_probability, reverse=True)
        beam = candidates[:width]
        if all(path.finished for path, _ in beam):
            break
    return beam[0][0]


if __name__ == "__main__":
    for signal in ([0.2, 1], [0.2, -1], [0, 0]):
        state = encode_signal(signal)[-1]
        for width in (1, 3):
            best = generate(DEMO, state, width=width)
            print(signal, f"width={width}", best.tokens,
                  f"log P={best.log_probability:.4f}", f"finished={best.finished}")
