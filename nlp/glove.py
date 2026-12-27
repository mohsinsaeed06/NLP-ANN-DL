"""Work through one GloVe term. Run with python -m nlp.glove.

X[i,j] counts context j around center i. Each pair of positions at
distance d contributes 1/d in both directions. Only observed pairs
enter the objective, so no log of a zero count is needed.
"""

from collections import Counter
from math import isfinite, log

from ann.gradient_check import numerical_gradient
from nlp.text_preprocessing import tokenize


def cooccurrences(sentences, window=2):
    """Build a sparse table without crossing sentence boundaries.

    >>> counts = cooccurrences(["A b c", "b a"])
    >>> counts["a", "b"], counts["b", "a"], counts["a", "c"]
    (2.0, 2.0, 0.5)
    >>> cooccurrences(["a a", "b"], window=1) == {("a", "a"): 2.0}
    True
    >>> cooccurrences(["one"], window=0)
    Traceback (most recent call last):
    ...
    ValueError: window must be a positive integer
    """
    if type(window) is not int or window < 1:
        raise ValueError("window must be a positive integer")
    counts = Counter()
    for sentence in sentences:
        words = tokenize(sentence)
        for i, center in enumerate(words):
            for j in range(i + 1, min(i + window + 1, len(words))):
                increment = 1 / (j - i)
                counts[center, words[j]] += increment
                counts[words[j], center] += increment
    return counts


def pair_loss(count, word, context, bias=0.0, context_bias=0.0,
              *, x_max=100.0, alpha=0.75):
    """Return weighted squared error and a flat gradient in argument order.

    The predicted log count is the dot product plus both biases.
    The weight reaches one at x_max and stays there for larger counts.

    >>> pair_loss(1, [2], [3], x_max=1)
    (36.0, [36.0, 24.0, 12.0, 12.0])
    >>> pair_loss(1, [2], [3], x_max=4, alpha=0.5)[0]
    18.0
    >>> pair_loss(4, [0], [0], bias=log(4), x_max=2)[0]
    0.0
    >>> pair_loss(0, [1], [1])
    Traceback (most recent call last):
    ...
    ValueError: count, x_max and alpha must be positive and finite
    """
    if any(not isfinite(v) or v <= 0 for v in (count, x_max, alpha)):
        raise ValueError("count, x_max and alpha must be positive and finite")
    word, context = list(word), list(context)
    if not word or len(word) != len(context):
        raise ValueError("Use equal, nonempty vector widths")
    if not all(map(isfinite, [*word, *context, bias, context_bias])):
        raise ValueError("Vectors and biases must be finite")
    weight = (count / x_max) ** alpha if count < x_max else 1.0
    prediction = sum(x * y for x, y in zip(word, context)) + bias + context_bias
    error = prediction - log(count)
    loss = weight * error * error
    slope = 2 * weight * error
    gradient = [slope * v for v in (*context, *word, 1, 1)]
    if not all(map(isfinite, [loss, *gradient])):
        raise ValueError("Nonfinite loss or gradient")
    return loss, gradient


def worked_example():
    """Check all six partial derivatives for a two-dimensional pair.

    >>> count, loss, error = worked_example()
    >>> count == 1.5 and loss > 0 and error < 1e-8
    True
    """
    counts = cooccurrences(["the phone looks good", "good phone"])
    count = counts["phone", "good"]
    parameters = [0.4, -0.2, 0.3, 0.6, 0.1, -0.05]

    def evaluate(p):
        return pair_loss(count, p[:2], p[2:4], p[4], p[5], x_max=4)

    loss, exact = evaluate(parameters)
    numeric = numerical_gradient(lambda p: evaluate(p)[0], parameters)
    return count, loss, max(abs(a - b) for a, b in zip(exact, numeric))


if __name__ == "__main__":
    count, loss, error = worked_example()
    print(f"X[phone, good] = {count}, weighted loss = {loss:.6f}")
    print(f"Maximum gradient error = {error:.2e}")
