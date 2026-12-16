"""Compare binary cross-entropy and squared probability error."""
from math import exp, isfinite, log1p
from .activations import sigmoid


def bce(logit, target):
    """Return binary cross-entropy and its derivative with respect to the logit."""
    if target not in (0, 1) or not isfinite(logit):
        raise ValueError("Expected a finite logit and a binary target")
    sign = 1 - 2 * target
    margin = sign * logit
    # Softplus of the signed margin avoids taking log(0).
    loss = max(margin, 0) + log1p(exp(-abs(margin)))
    return loss, sign * sigmoid(margin)


if __name__ == "__main__":
    print("logit  target  BCE       squared error  BCE gradient")
    for z in (-4, 0, 4):
        for y in (0, 1):
            loss, grad = bce(z, y)
            mse = (sigmoid(z) - y) ** 2
            print(f"{z:5}  {y:6}  {loss:8.5f}  {mse:13.5f}  {grad:12.5f}")
