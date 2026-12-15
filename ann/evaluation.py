"""Evaluate a binary classifier with labels 0 and 1."""


def binary_metrics(actual, predicted):
    actual, predicted = list(actual), list(predicted)
    if not actual or len(actual) != len(predicted):
        raise ValueError("Provide equal, nonempty label sequences")
    if any(label not in (0, 1) for label in actual + predicted):
        raise ValueError("Labels must be 0 or 1")

    tp = fp = tn = fn = 0
    for a, p in zip(actual, predicted):
        if a == 1:
            if p == 1:
                tp += 1
            else:
                fn += 1
        elif p == 1:
            fp += 1
        else:
            tn += 1

    # Use zero when a metric has no defined denominator.
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": (tp + tn) / len(actual),
            "precision": precision, "recall": recall, "f1": f1}


if __name__ == "__main__":
    actual = [1, 1, 1, 0, 0, 0]
    predicted = [1, 0, 1, 0, 0, 1]
    for name, value in binary_metrics(actual, predicted).items():
        print(f"{name}: {value:.3f}" if isinstance(value, float) else f"{name}: {value}")
