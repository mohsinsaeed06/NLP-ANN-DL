"""Train the XOR network using binary cross-entropy instead of MSE."""
from math import isfinite

from .activations import sigmoid
from .binary_loss import bce
from .xor_network import DATA, INITIAL, forward


def loss_and_gradient(p):
    total = 0.0
    gradient = [0.0] * len(INITIAL)
    for row, target in DATA:
        x, y = row
        h1, h2, logit = forward(p, row)
        loss, error = bce(logit, target)
        total += loss
        d1 = error * p[6] * (1 - h1 ** 2)
        d2 = error * p[7] * (1 - h2 ** 2)
        step = (d1 * x, d1 * y, d1, d2 * x, d2 * y, d2,
                error * h1, error * h2, error)
        gradient = [a + b for a, b in zip(gradient, step)]
    n = len(DATA)
    return total / n, [g / n for g in gradient]


def train(epochs=2000, lr=0.5):
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not isfinite(lr) or lr <= 0:
        raise ValueError("lr must be positive and finite")
    p = list(INITIAL)
    for _ in range(epochs):
        _, gradient = loss_and_gradient(p)
        p = [w - lr * g for w, g in zip(p, gradient)]
        if not all(isfinite(w) for w in p):
            raise ValueError("Nonfinite weights; reduce the learning rate")
    return p


if __name__ == "__main__":
    p = train()
    print(f"BCE: {loss_and_gradient(INITIAL)[0]:.6f} -> {loss_and_gradient(p)[0]:.6f}")
    for row, target in DATA:
        prob = sigmoid(forward(p, row)[2])
        print(f"{row}: probability={prob:.3f}, class={int(prob >= 0.5)}, target={target}")
