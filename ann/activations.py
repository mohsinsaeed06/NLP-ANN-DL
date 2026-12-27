from math import exp, tanh


def sigmoid(x):
    if x >= 0:
        return 1 / (1 + exp(-x))
    z = exp(x)
    return z / (1 + z)


def relu(x):
    return max(0.0, x)


def sigmoid_grad(x):
    # Avoid subtracting a sigmoid value that has rounded to one.
    z = exp(-abs(x))
    return z / (1 + z) ** 2


def relu_grad(x):
    # Use zero as the derivative convention at the kink.
    return float(x > 0)


if __name__ == "__main__":
    for x in (-2, 0, 2):
        print(f"{x:2}: sigmoid={sigmoid(x):.3f}, tanh={tanh(x):.3f}, relu={relu(x):.3f}")
