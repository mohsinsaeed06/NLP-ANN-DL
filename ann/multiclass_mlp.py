"""Train a nonlinear classifier on three rings with full-batch descent.

Run with python -m ann.multiclass_mlp. Each hidden unit learns an affine
function of x and y followed by tanh. A linear readout maps the hidden
features to three logits. Parameters are flattened for gradient checking.
"""

from math import cos, isfinite, pi, sin, tanh
from random import Random

from ann.evaluation import multiclass_metrics
from ann.gradient_check import numerical_gradient
from ann.softmax_loss import softmax_cross_entropy


RADII = (0.3, 1.5, 3.0)
POINTS = 16
HIDDEN = 8
OUTPUTS = len(RADII)
SIZE = 3 * HIDDEN + OUTPUTS * (HIDDEN + 1)


def rings(offset=0.0):
    """Sample evenly spaced points per class. Rotate the angles for evaluation."""
    return [((radius * cos(angle), radius * sin(angle)), label)
            for label, radius in enumerate(RADII)
            for angle in (offset + j * 2 * pi / POINTS for j in range(POINTS))]


def initialize(seed=42):
    """Break hidden-unit symmetry with a private random generator."""
    rng = Random(seed)
    return [rng.uniform(-0.7, 0.7) for _ in range(SIZE)]


def forward(parameters, point):
    """Return the hidden activations with a bias feature and the logits."""
    if len(parameters) != SIZE:
        raise ValueError(f"Expected {SIZE} parameters")
    x, y = point
    if not all(map(isfinite, (x, y, *parameters))):
        raise ValueError("Inputs and parameters must be finite")
    hidden = []
    for i in range(0, 3 * HIDDEN, 3):
        wx, wy, bias = parameters[i:i + 3]
        z = wx * x + wy * y + bias
        if not isfinite(z):
            raise ValueError("Nonfinite preactivation")
        hidden.append(tanh(z))
    hidden.append(1.0)
    logits = []
    for start in range(3 * HIDDEN, SIZE, HIDDEN + 1):
        weights = parameters[start:start + HIDDEN + 1]
        logits.append(sum(w * h for w, h in zip(weights, hidden)))
    if not all(map(isfinite, logits)):
        raise ValueError("Nonfinite logits")
    return hidden, logits


def loss_and_gradient(parameters, samples):
    """Backpropagate mean cross-entropy through both layers.

    >>> params = initialize()
    >>> batch = rings()[::13]
    >>> loss, analytic = loss_and_gradient(params, batch)
    >>> numeric = numerical_gradient(lambda p: loss_and_gradient(p, batch)[0], params)
    >>> max(abs(a - b) for a, b in zip(analytic, numeric)) < 1e-8
    True
    >>> loss_and_gradient(params, [])
    Traceback (most recent call last):
    ...
    ValueError: Provide at least one training example
    """
    gradient = [0.0] * SIZE
    total = 0.0
    count = 0
    for point, label in samples:
        point = tuple(point)
        hidden, logits = forward(parameters, point)
        _, loss, errors = softmax_cross_entropy(logits, label)
        total += loss
        count += 1
        # Each class sends an error signal back to every hidden unit.
        dh = [0.0] * HIDDEN
        for c, error in enumerate(errors):
            start = 3 * HIDDEN + c * (HIDDEN + 1)
            for j, value in enumerate(hidden):
                gradient[start + j] += error * value
            for j in range(HIDDEN):
                dh[j] += error * parameters[start + j]
        for j, upstream in enumerate(dh):
            delta = upstream * (1 - hidden[j] ** 2)
            for k, value in enumerate((*point, 1.0)):
                gradient[3 * j + k] += delta * value

    if not count:
        raise ValueError("Provide at least one training example")
    if not all(map(isfinite, [total, *gradient])):
        raise ValueError("Nonfinite batch loss or gradient")
    return total / count, [g / count for g in gradient]


def train(epochs=500, lr=0.4, seed=42):
    """Fit the fixed training rings and return parameters and loss history.

    >>> fitted, losses = train()
    >>> len(losses) == 501 and losses[-1] < losses[0] * 0.2
    True
    >>> evaluate(fitted)["accuracy"] >= 0.9
    True
    >>> train(epochs=0)
    Traceback (most recent call last):
    ...
    ValueError: epochs must be a positive integer
    """
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    parameters, samples = initialize(seed), rings()
    history = []
    for _ in range(epochs):
        loss, gradient = loss_and_gradient(parameters, samples)
        history.append(loss)
        parameters = [w - lr * g for w, g in zip(parameters, gradient)]
    history.append(loss_and_gradient(parameters, samples)[0])
    return parameters, history


def evaluate(parameters):
    """Check new angles at the same three radii as the training data."""
    actual, predicted = [], []
    for point, target in rings(pi / POINTS):
        _, scores = forward(parameters, point)
        actual.append(target)
        predicted.append(max(range(OUTPUTS), key=scores.__getitem__))
    return multiclass_metrics(actual, predicted, OUTPUTS)


if __name__ == "__main__":
    parameters, history = train()
    print(f"Training loss {history[0]:.4f} -> {history[-1]:.4f}")
    report = evaluate(parameters)
    print(f"Accuracy on rotated points {report['accuracy']:.1%}")
    print("Confusion matrix with true labels as rows")
    for row in report["confusion_matrix"]:
        print(row)
