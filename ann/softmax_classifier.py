"""Train a linear classifier on three classes using batch gradient descent."""
from math import isfinite

from .evaluation import multiclass_metrics
from .softmax_loss import softmax_cross_entropy


# Each class occupies a different region of the two-dimensional input space.
DATA = [((2, 0), 0), ((2, 1), 0), ((0, 2), 1),
        ((1, 2), 1), ((-2, -1), 2), ((-1, -2), 2)]
INITIAL = (0.0,) * 9  # two weights and a bias for each of three classes


def logits(parameters, row):
    x, y = row
    return [parameters[i] * x + parameters[i + 1] * y + parameters[i + 2]
            for i in range(0, len(INITIAL), 3)]


def loss_and_gradient(parameters):
    total = 0.0
    gradient = [0.0] * len(INITIAL)
    for row, target in DATA:
        _, loss, errors = softmax_cross_entropy(logits(parameters, row), target)
        total += loss
        # Each logit's gradient is multiplied by the input and bias terms.
        for c, error in enumerate(errors):
            for j, feature in enumerate((*row, 1)):
                gradient[3 * c + j] += error * feature
    return total / len(DATA), [g / len(DATA) for g in gradient]


def train(epochs=400, lr=0.2):
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not isfinite(lr) or lr <= 0:
        raise ValueError("lr must be positive and finite")
    parameters = list(INITIAL)
    for _ in range(epochs):
        _, gradient = loss_and_gradient(parameters)
        parameters = [w - lr * g for w, g in zip(parameters, gradient)]
        if not all(isfinite(w) for w in parameters):
            raise ValueError("Nonfinite weights; reduce the learning rate")
    return parameters


def predict(parameters, row):
    scores = logits(parameters, row)
    if not all(isfinite(score) for score in scores):
        raise ValueError("Nonfinite logits")
    return max(range(len(scores)), key=scores.__getitem__)


if __name__ == "__main__":
    parameters = train()
    print(f"Training loss: {loss_and_gradient(INITIAL)[0]:.4f} -> "
          f"{loss_and_gradient(parameters)[0]:.4f}")
    # Separate examples illustrate predictions outside the training set.
    examples = [((3, 0), 0), ((0, 3), 1), ((-3, -3), 2)]
    predicted = [predict(parameters, row) for row, _ in examples]
    report = multiclass_metrics([target for _, target in examples], predicted, 3)
    for (row, target), label in zip(examples, predicted):
        print(f"{row}: predicted={label}, target={target}")
    print(f"Example accuracy: {report['accuracy']:.3f}")
