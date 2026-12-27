"""A scalar recurrent neural network and backpropagation through time.

The hidden state h[t] = tanh(w_x*x[t] + w_h*h[t-1] + b)
is also the prediction at the final time step. The same three parameters
are shared across all steps. This small sequence regression example
illustrates BPTT without external libraries.

Run: python -m ann.rnn_bptt
Test: python -m doctest ann/rnn_bptt.py
"""

from itertools import product
from math import isfinite, tanh
from statistics import mean

from ann.gradient_check import numerical_gradient


def hidden_states(sequence, parameters):
    """Return h[0] (zero) followed by the state after each input.

    >>> [round(h, 4) for h in hidden_states([1, -1], (0.5, 0.0, 0.0))]
    [0.0, 0.4621, -0.4621]
    >>> hidden_states([1, -1], (0.5, 0.8, 0)) != hidden_states([-1, 1], (0.5, 0.8, 0))
    True
    >>> hidden_states([], (0.5, 0.8, 0))
    Traceback (most recent call last):
    ...
    ValueError: Provide a nonempty sequence of finite inputs
    """
    sequence = list(sequence)
    if not sequence or not all(isfinite(x) for x in sequence):
        raise ValueError("Provide a nonempty sequence of finite inputs")
    wx, wh, bias = parameters
    if not all(isfinite(w) for w in (wx, wh, bias)):
        raise ValueError("Parameters must be finite")
    states = [0.0]
    for x in sequence:
        z = wx * x + wh * states[-1] + bias
        if not isfinite(z):
            raise ValueError("Nonfinite preactivation")
        states.append(tanh(z))
    return states


def loss_and_gradient(sequence, target, parameters):
    """Return half-squared error and gradients for wx, wh and bias.

    The final-state error travels backward through the recurrent weight.
    Contributions from each step accumulate because the weights are shared.

    >>> sequence = [0.2, -0.4, 0.8]
    >>> parameters = [0.3, 0.5, -0.1]
    >>> _, analytic = loss_and_gradient(sequence, 0.3, parameters)
    >>> numeric = numerical_gradient(lambda p: loss_and_gradient(sequence, 0.3, p)[0], parameters)
    >>> max(abs(a - n) for a, n in zip(analytic, numeric)) < 1e-8
    True
    >>> loss_and_gradient([1], 0, (0, 0, 0))
    (0.0, [0.0, 0.0, 0.0])
    """
    sequence = list(sequence)
    parameters = tuple(parameters)
    if not isfinite(target):
        raise ValueError("Target must be finite")
    states = hidden_states(sequence, parameters)
    _, wh, _ = parameters
    error = states[-1] - target
    loss = 0.5 * error * error
    gradient = [0.0, 0.0, 0.0]
    dh = error
    for t in range(len(sequence), 0, -1):
        delta = dh * (1 - states[t] ** 2)
        gradient[0] += delta * sequence[t - 1]
        gradient[1] += delta * states[t - 1]
        gradient[2] += delta
        dh = delta * wh
    if not isfinite(loss) or not all(isfinite(g) for g in gradient):
        raise ValueError("Nonfinite loss or gradient")
    return loss, gradient


# A synthetic target uses recent inputs more strongly than older ones.
# Each sequence contains the same kinds of values in different orders.
DATA = [(values, (values[0] + 2 * values[1] + 4 * values[2]) / 10)
        for values in product((-1.0, 1.0), repeat=3)]


def batch_loss_and_gradient(samples, parameters):
    """Average the sequence losses and parameter gradients."""
    parameters = tuple(parameters)
    rows = []
    for sequence, target in samples:
        loss, gradients = loss_and_gradient(sequence, target, parameters)
        rows.append((loss, *gradients))
    if not rows:
        raise ValueError("Provide at least one sequence")

    # statistics.mean uses exact ratios for float inputs. This avoids
    # overflowing a running sum or rounding tiny terms away before averaging.
    losses, *columns = zip(*rows)
    return mean(losses), [mean(column) for column in columns]


def train(samples, epochs=300, lr=0.2):
    """Learn the shared weights by full-batch gradient descent.

    >>> parameters, history = train(DATA)
    >>> history[-1] < history[0] * 0.05
    True
    >>> len(history)
    301
    >>> parameters[1] > 0
    True
    >>> train(DATA, epochs=0)
    Traceback (most recent call last):
    ...
    ValueError: epochs must be a positive integer
    """
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not isfinite(lr) or lr <= 0:
        raise ValueError("lr must be positive and finite")
    samples = [(tuple(sequence), target) for sequence, target in samples]
    parameters = [0.1, 0.1, 0.0]
    history = []
    for _ in range(epochs):
        loss, gradient = batch_loss_and_gradient(samples, parameters)
        history.append(loss)
        parameters = [w - lr * g for w, g in zip(parameters, gradient)]
        if not all(isfinite(w) for w in parameters):
            raise ValueError("Nonfinite weights; reduce learning rate")
    history.append(batch_loss_and_gradient(samples, parameters)[0])
    return parameters, history


if __name__ == "__main__":
    parameters, history = train(DATA)
    print(f"Mean half-squared error: {history[0]:.6f} -> {history[-1]:.6f}")
    print("Learned wx, wh, bias:", [round(x, 4) for x in parameters])
    for sequence, target in DATA:
        states = hidden_states(sequence, parameters)
        print(f"{sequence}: states={[round(h, 3) for h in states[1:]]}, "
              f"target={target:.3f}")
