"""Fit y = w*x + b by minimizing mean squared error."""

from math import isfinite


def _finite_float(value, name):
    """Reject nonnumeric inputs and numbers outside the finite float range."""
    try:
        if isfinite(value):
            return float(value)
    except (TypeError, OverflowError):
        pass
    raise ValueError(f"{name} must be a finite number")


def _training_pairs(samples):
    pairs = []
    for i, (x, y) in enumerate(samples, start=1):
        pairs.append((_finite_float(x, f"Sample {i} input"),
                      _finite_float(y, f"Sample {i} target")))
    if not pairs:
        raise ValueError("Provide at least one (x, y) pair")
    return pairs


def _evaluate(samples, w, b):
    loss = dw = db = 0.0
    for x, y in samples:
        error = w * x + b - y
        loss += error * error
        dw += 2 * error * x
        db += 2 * error
    if not all(map(isfinite, (loss, dw, db))):
        raise ValueError("Nonfinite loss or gradient. Try scaling the data.")
    n = len(samples)
    return loss / n, dw / n, db / n


def loss_and_gradients(samples, w, b):
    """Return MSE and its partial derivatives with respect to w and b."""
    return _evaluate(_training_pairs(samples), _finite_float(w, "Weight"),
                     _finite_float(b, "Bias"))


def fit(samples, lr=0.1, steps=200):
    """Batch gradient descent from zero weights on small, scaled data."""
    lr = _finite_float(lr, "lr")
    if lr <= 0:
        raise ValueError("lr must be positive and finite")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    samples = _training_pairs(samples)
    w = b = 0.0
    history = []
    for _ in range(steps):
        loss, dw, db = _evaluate(samples, w, b)
        history.append(loss)
        w -= lr * dw
        b -= lr * db
        if not isfinite(w) or not isfinite(b):
            raise ValueError("Nonfinite coefficient update. Reduce the learning rate.")
    history.append(_evaluate(samples, w, b)[0])
    return w, b, history


if __name__ == "__main__":
    data = [(-1, -1), (0, 1), (1, 3)]
    w, b, losses = fit(data)
    print(f"w={w:.3f}, b={b:.3f}")
    print(f"MSE: {losses[0]:.3f} -> {losses[-1]:.6f}")
    print(f"Prediction at x=2: {w * 2 + b:.3f}")
