"""Stable softmax probabilities and multiclass cross-entropy."""
from math import exp, isfinite, log1p


def softmax_cross_entropy(logits, target):
    """Return probabilities, loss and the gradient with respect to each logit."""
    logits = list(logits)
    if len(logits) < 2 or not all(isfinite(z) for z in logits):
        raise ValueError("Provide at least two finite logits")
    if type(target) is not int or not 0 <= target < len(logits):
        raise ValueError("target must be a valid class index")

    # Subtracting the maximum keeps the largest exponential at one.
    maximum = max(logits)
    shifted = [z - maximum for z in logits]
    weights = [exp(z) for z in shifted]
    total = sum(weights)
    probabilities = [w / total for w in weights]
    peak = weights.index(1.0)
    # log1p also preserves very small losses for confident predictions.
    loss = log1p(sum(w for i, w in enumerate(weights) if i != peak)) - shifted[target]
    gradient = probabilities.copy()
    gradient[target] = -sum(p for i, p in enumerate(probabilities) if i != target)
    return probabilities, loss, gradient


if __name__ == "__main__":
    logits = [2.0, 1.0, -1.0]
    for target in range(len(logits)):
        probabilities, loss, gradient = softmax_cross_entropy(logits, target)
        print(f"target={target}, loss={loss:.4f}, probabilities="
              f"{[round(p, 4) for p in probabilities]}, "
              f"gradient={[round(g, 4) for g in gradient]}")
