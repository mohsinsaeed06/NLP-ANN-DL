"""Check softmax cross-entropy gradients using central finite differences.

Run with python -m ann.gradient_check.
Test with python -m doctest ann/gradient_check.py.
"""

from math import isfinite, isclose

from ann.softmax_loss import softmax_cross_entropy


def numerical_gradient(loss_fn, parameters, step=1e-5):
    """Approximate each partial derivative without mutating parameters.

    Perturb one coordinate at a time while holding all others fixed.
    If rounding leaves either side unchanged, retry with a larger step.

    >>> values = [2.0, -3.0]
    >>> [round(g, 6) for g in numerical_gradient(lambda p: sum(x*x for x in p), values)]
    [4.0, -6.0]
    >>> values
    [2.0, -3.0]
    >>> numerical_gradient(lambda p: 0, [1], step=0)
    Traceback (most recent call last):
    ...
    ValueError: step must be positive and finite
    """
    if not isfinite(step) or step <= 0:
        raise ValueError("step must be positive and finite")
    parameters = list(parameters)
    if not parameters or not all(isfinite(x) for x in parameters):
        raise ValueError("Provide at least one finite parameter")
    gradient = []
    for i, value in enumerate(parameters):
        plus, minus = parameters.copy(), parameters.copy()
        plus[i] += step
        minus[i] -= step
        if not minus[i] < value < plus[i]:
            raise ValueError(f"step is too small to move parameter {i} in both directions")
        width = plus[i] - minus[i]
        if not isfinite(width):
            raise ValueError("step cannot resolve a finite perturbation")
        high, low = loss_fn(plus), loss_fn(minus)
        estimate = (high - low) / width
        if not isfinite(estimate):
            raise ValueError("Loss must produce a finite derivative estimate")
        gradient.append(estimate)
    return gradient


def check_softmax_gradient(logits, target, step=1e-5):
    """Compare the analytical gradient with numerical estimates.

    >>> check_softmax_gradient([2.0, 1.0, -1.0], 1)["passed"]
    True
    >>> all(check_softmax_gradient([1000.0, 999.0, 998.0], c)["passed"] for c in range(3))
    True
    >>> check_softmax_gradient([0.0, 0.0, 0.0], 2)["max_error"] < 1e-8
    True
    """
    logits = list(logits)
    _, _, analytic = softmax_cross_entropy(logits, target)
    numeric = numerical_gradient(
        lambda values: softmax_cross_entropy(values, target)[1], logits, step
    )
    errors = [abs(a - n) for a, n in zip(analytic, numeric)]
    return {
        "analytic": analytic,
        "numeric": numeric,
        "max_error": max(errors),
        "passed": all(isclose(a, n, abs_tol=1e-7, rel_tol=1e-5)
                      for a, n in zip(analytic, numeric)),
    }


if __name__ == "__main__":
    report = check_softmax_gradient([2.0, 1.0, -1.0], target=1)
    print("Logit  Analytical  Numerical")
    for i, (a, n) in enumerate(zip(report["analytic"], report["numeric"])):
        print(f"{i:5d}  {a:10.6f}  {n:9.6f}")
    print(f"Maximum absolute error: {report['max_error']:.2e}")
    print("Gradient check:", "PASS" if report["passed"] else "FAIL")
