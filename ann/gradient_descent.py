"""Fit y = w*x + b by minimizing mean squared error."""

from math import isfinite


def loss_and_gradients(samples, w, b):
    """Return MSE and its partial derivatives with respect to w and b."""
    if not samples:
        raise ValueError("Provide at least one (x, y) pair")
    loss = dw = db = 0.0
    for x, y in samples:
        error = w * x + b - y
        loss += error ** 2
        dw += 2 * error * x
        db += 2 * error
    n = len(samples)
    return loss / n, dw / n, db / n


def fit(samples, lr=0.1, steps=200):
    """Batch gradient descent from zero weights on small, scaled data."""
    samples = list(samples)
    if not isfinite(lr) or lr <= 0:
        raise ValueError("lr must be positive and finite")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    w = b = 0.0
    history = []
    for _ in range(steps):
        loss, dw, db = loss_and_gradients(samples, w, b)
        history.append(loss)
        w -= lr * dw
        b -= lr * db
    history.append(loss_and_gradients(samples, w, b)[0])
    return w, b, history


if __name__ == "__main__":
    data = [(-1, -1), (0, 1), (1, 3)]
    w, b, losses = fit(data)
    print(f"w={w:.3f}, b={b:.3f}")
    print(f"MSE: {losses[0]:.3f} -> {losses[-1]:.6f}")
    print(f"Prediction at x=2: {w * 2 + b:.3f}")
