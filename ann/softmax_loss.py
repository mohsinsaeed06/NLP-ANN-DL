"""Softmax classification, entropy and KL divergence in natural log units."""
from math import exp, fsum, inf, isclose, isfinite, log, log1p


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


def distribution_metrics(target, predicted):
    """Return entropy H(P), cross-entropy H(P,Q) and KL(P || Q) in nats.

    Each pair of entries must refer to the same class. Terms with zero
    target mass contribute zero. Positive mass assigned zero probability
    by Q gives infinite cross-entropy and divergence.

    >>> p, q = [0.75, 0.25], [0.5, 0.5]
    >>> h, ce, kl = distribution_metrics(p, q)
    >>> round(h, 6), round(ce, 6), round(kl, 6)
    (0.562335, 0.693147, 0.130812)
    >>> isclose(ce, h + kl)
    True
    >>> distribution_metrics(q, p)[2] > kl
    True
    >>> distribution_metrics([0, 1], [0, 1])
    (0.0, 0.0, 0.0)
    >>> distribution_metrics([1, 0], [0, 1])
    (0.0, inf, inf)
    >>> probs, loss, _ = softmax_cross_entropy([2, 1, -1], 1)
    >>> isclose(distribution_metrics([0, 1, 0], probs)[1], loss)
    True
    >>> distribution_metrics([0.2, 0.4], [0.5, 0.5])
    Traceback (most recent call last):
    ...
    ValueError: Each distribution must sum to one
    """
    p, q = list(target), list(predicted)
    if not p or len(p) != len(q):
        raise ValueError("Expected equal, nonempty distributions")
    for row in (p, q):
        if any(not isfinite(x) or not 0 <= x <= 1 for x in row):
            raise ValueError("Probabilities must be finite and between zero and one")
        if not isclose(fsum(row), 1.0, rel_tol=1e-12):
            raise ValueError("Each distribution must sum to one")

    entropy = fsum(-a * log(a) for a in p if a)
    if any(a and not b for a, b in zip(p, q)):
        return entropy, inf, inf
    cross_entropy = fsum(-a * log(b) for a, b in zip(p, q) if a)
    # Subtract the logs separately to avoid forming a potentially huge ratio.
    divergence = fsum(a * (log(a) - log(b)) for a, b in zip(p, q) if a)
    return entropy, cross_entropy, max(0.0, divergence)


if __name__ == "__main__":
    logits = [2.0, 1.0, -1.0]
    for target in range(len(logits)):
        probabilities, loss, gradient = softmax_cross_entropy(logits, target)
        print(f"target={target}, loss={loss:.4f}, probabilities="
              f"{[round(p, 4) for p in probabilities]}, "
              f"gradient={[round(g, 4) for g in gradient]}")

    p, q = [0.75, 0.25], [0.5, 0.5]
    h, ce, kl = distribution_metrics(p, q)
    print(f"H(P) = {h:.6f}, H(P,Q) = {ce:.6f}, KL(P || Q) = {kl:.6f}")
    print(f"KL(Q || P) = {distribution_metrics(q, p)[2]:.6f}")
