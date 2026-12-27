"""Learn XOR with two tanh hidden units and a linear output."""
from math import isfinite, tanh


DATA = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]
INITIAL = (0.4, -0.3, -0.1, 0.2, 0.7, 0.1, 0.5, -0.6, 0.0)


def forward(p, row):
    x, y = row
    h1 = tanh(p[0] * x + p[1] * y + p[2])
    h2 = tanh(p[3] * x + p[4] * y + p[5])
    return h1, h2, p[6] * h1 + p[7] * h2 + p[8]


def loss(p):
    return sum((forward(p, row)[2] - target) ** 2
               for row, target in DATA) / len(DATA)


def gradient(p):
    g = [0.0] * len(p)
    for row, target in DATA:
        x, y = row
        h1, h2, out = forward(p, row)
        error = 2 * (out - target) / len(DATA)
        # Chain rule through the output weights and tanh derivatives.
        d1 = error * p[6] * (1 - h1 ** 2)
        d2 = error * p[7] * (1 - h2 ** 2)
        step = (d1 * x, d1 * y, d1, d2 * x, d2 * y, d2,
                error * h1, error * h2, error)
        g = [a + b for a, b in zip(g, step)]
    return g


def train(epochs=2000, lr=0.1):
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not isfinite(lr) or lr <= 0:
        raise ValueError("lr must be positive and finite")
    p = list(INITIAL)
    for _ in range(epochs):
        p = [w - lr * g for w, g in zip(p, gradient(p))]
    return p


if __name__ == "__main__":
    p = train()
    print(f"MSE: {loss(INITIAL):.6f} -> {loss(p):.6f}")
    for row, target in DATA:
        score = forward(p, row)[2]
        print(f"{row}: score={score:.3f}, class={int(score >= 0.5)}, target={target}")
