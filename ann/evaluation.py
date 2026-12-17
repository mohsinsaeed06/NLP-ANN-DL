"""Evaluate binary and multiclass classifiers."""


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


def multiclass_metrics(actual, predicted, n_classes):
    """Use integer labels 0 to n_classes - 1 and rows=true, columns=predicted.

    Macro F1 averages all declared classes, including absent classes (F1=0).
    Weighted F1 weights each class by its number of actual examples.
    """
    if type(n_classes) is not int or n_classes < 2:
        raise ValueError("n_classes must be an integer >= 2")
    actual, predicted = list(actual), list(predicted)
    if not actual or len(actual) != len(predicted):
        raise ValueError("Provide equal, nonempty label sequences")
    if any(type(label) is not int or not 0 <= label < n_classes
           for label in actual + predicted):
        raise ValueError("Labels must be valid integer class indices")

    matrix = [[0] * n_classes for _ in range(n_classes)]
    for a, p in zip(actual, predicted):
        matrix[a][p] += 1

    per_class = []
    for c in range(n_classes):
        tp = matrix[c][c]
        support = sum(matrix[c])
        predicted_count = sum(row[c] for row in matrix)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * tp / (support + predicted_count) if support + predicted_count else 0.0
        per_class.append({"precision": precision, "recall": recall,
                          "f1": f1, "support": support})

    return {"confusion_matrix": matrix, "per_class": per_class,
            "accuracy": sum(matrix[c][c] for c in range(n_classes)) / len(actual),
            "macro_f1": sum(item["f1"] for item in per_class) / n_classes,
            "weighted_f1": sum(item["f1"] * item["support"]
                               for item in per_class) / len(actual)}


if __name__ == "__main__":
    actual = [1, 1, 1, 0, 0, 0]
    predicted = [1, 0, 1, 0, 0, 1]
    for name, value in binary_metrics(actual, predicted).items():
        print(f"{name}: {value:.3f}" if isinstance(value, float) else f"{name}: {value}")

    report = multiclass_metrics([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 0, 2], 3)
    print("\nMulticlass confusion matrix (true rows, predicted columns):")
    for row in report["confusion_matrix"]:
        print(row)
    print(f"Accuracy: {report['accuracy']:.3f}")
    print(f"Macro F1: {report['macro_f1']:.3f}")
    print(f"Weighted F1: {report['weighted_f1']:.3f}")

    imbalanced = multiclass_metrics([0, 0, 0, 0, 1, 2], [0] * 6, 3)
    print(f"Imbalanced example: accuracy={imbalanced['accuracy']:.3f}, "
          f"macro F1={imbalanced['macro_f1']:.3f}, "
          f"weighted F1={imbalanced['weighted_f1']:.3f}")
