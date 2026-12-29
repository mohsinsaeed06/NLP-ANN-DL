"""Train a single perceptron using only Python's standard library.

Run from the repository root: python ann/perceptron.py
A single perceptron learns a linear decision boundary. It can learn AND and
OR, but it cannot represent XOR for the original two input features.
"""

from math import isfinite


class Perceptron:
    """Binary classifier with labels 0 and 1 and a deterministic training order.

    ``epochs_`` counts completed passes through the training data.
    ``errors_`` records the number of updates in each pass.
    ``converged_`` is True when a complete pass needs no updates.
    """

    def __init__(self, lr=0.1, max_epochs=100):
        lr = float(lr)
        if not isfinite(lr) or lr <= 0:
            raise ValueError("lr must be a positive, finite number")
        if type(max_epochs) is not int or max_epochs < 1:
            raise ValueError("max_epochs must be a positive integer")
        self.lr = lr
        self.max_epochs = max_epochs
        self.w = None
        self.b = 0.0
        self.epochs_ = 0
        self.errors_ = []
        self.converged_ = False

    @staticmethod
    def _check_row(row):
        row = [float(value) for value in row]
        if not row or not all(isfinite(value) for value in row):
            raise ValueError("Each row must contain finite numeric features")
        return row

    def predict(self, row):
        """Return the label for one feature row; zero score maps to label 1."""
        if self.w is None:
            raise RuntimeError("Call fit before predict")
        row = self._check_row(row)
        if len(row) != len(self.w):
            raise ValueError("Feature count does not match the fitted model")
        score = sum(weight * value for weight, value in zip(self.w, row)) + self.b
        if not isfinite(score):
            raise ValueError("Prediction score is not finite; scale features or reduce lr")
        return int(score >= 0)

    def fit(self, x, y):
        """Reset the model, train on rows x and labels y, and return self."""
        x = [self._check_row(row) for row in x]
        y = list(y)
        if not x or len(x) != len(y):
            raise ValueError("Provide at least one row and one label per row")
        width = len(x[0])
        if any(len(row) != width for row in x):
            raise ValueError("All rows must have the same number of features")
        if any(label not in (0, 1) for label in y):
            raise ValueError("Labels must be 0 or 1")

        self.w = [0.0] * width
        self.b = 0.0
        self.epochs_ = 0
        self.errors_ = []
        self.converged_ = False
        for epoch in range(1, self.max_epochs + 1):
            errors = 0
            for row, label in zip(x, y):
                delta = self.lr * (label - self.predict(row))
                if delta:
                    new_w = [w + delta * value for w, value in zip(self.w, row)]
                    new_b = self.b + delta
                    if not all(isfinite(value) for value in new_w) or not isfinite(new_b):
                        raise ValueError("Training update is not finite; scale features or reduce lr")
                    self.w = new_w
                    self.b = new_b
                    errors += 1
            self.epochs_ = epoch
            self.errors_.append(errors)
            if errors == 0:
                self.converged_ = True
                break
        return self


def main():
    x = [(0, 0), (0, 1), (1, 0), (1, 1)]
    gates = {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1]}
    for name, labels in gates.items():
        model = Perceptron().fit(x, labels)
        print(f"{name}: epochs={model.epochs_}, converged={model.converged_}")
        for row, expected in zip(x, labels):
            print(f"  {row} -> {model.predict(row)} (expected {expected})")
    print("XOR needs a richer representation or a network with a hidden layer.")


if __name__ == "__main__":
    main()
