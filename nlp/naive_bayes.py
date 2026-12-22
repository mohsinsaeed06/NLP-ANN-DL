"""Multinomial Naive Bayes text classification from word counts."""
from collections import Counter, defaultdict
from math import log

from ann.data_split import stratified_indices
from ann.evaluation import multiclass_metrics

from .text_preprocessing import tokenize
from .word_counts import word_counts


class NaiveBayes:
    def __init__(self, samples):
        documents = Counter()
        counts = defaultdict(Counter)
        vocabulary = set()
        for text, label in samples:
            if not isinstance(label, str) or not label:
                raise ValueError("Class labels must be nonempty strings")
            words = word_counts(text)
            documents[label] += 1
            counts[label].update(words)
            vocabulary.update(words)
        if len(documents) < 2 or not vocabulary:
            raise ValueError("Provide at least two classes and a nonempty vocabulary")
        self.labels = sorted(documents)
        self.vocabulary = vocabulary
        self._prior = {label: log(n / sum(documents.values()))
                       for label, n in documents.items()}
        self._counts = counts
        self._denominator = {label: sum(counts[label].values()) + len(vocabulary)
                             for label in self.labels}

    def log_scores(self, text):
        """Log prior plus word log-likelihoods; ignore unseen words."""
        words = word_counts(text)
        return {
            label: self._prior[label] + sum(
                count * log((self._counts[label][word] + 1) /
                            self._denominator[label])
                for word, count in words.items() if word in self.vocabulary)
            for label in self.labels
        }

    def predict(self, text):
        scores = self.log_scores(text)
        return max(self.labels, key=scores.__getitem__)


def evaluate_holdout(samples, test_fraction=0.25, seed=42):
    """Evaluate on unseen normalized documents, keeping duplicates together.

    The test fraction is applied to distinct document groups per class,
    so its fraction of original rows may differ. Conflicting labels for
    identical normalized tokens make a class-stratified grouping ambiguous.
    """
    samples = list(samples)
    groups = {}
    group_labels = {}
    for i, (text, label) in enumerate(samples):
        if not isinstance(label, str) or not label:
            raise ValueError("Class labels must be nonempty strings")
        key = tuple(tokenize(text))
        if key in group_labels and group_labels[key] != label:
            raise ValueError("Identical normalized documents have conflicting labels")
        group_labels[key] = label
        groups.setdefault(key, []).append(i)

    # Split distinct documents, then expand back to original row indices.
    keys = list(groups)
    labels = [group_labels[key] for key in keys]
    if not labels or any(n < 2 for n in Counter(labels).values()):
        raise ValueError("Every class needs at least two distinct normalized documents")
    train_groups, test_groups = stratified_indices(labels, test_fraction, seed)
    train = [i for group in train_groups for i in groups[keys[group]]]
    test = [i for group in test_groups for i in groups[keys[group]]]
    model = NaiveBayes(samples[i] for i in train)
    class_ids = {label: i for i, label in enumerate(model.labels)}
    actual = [class_ids[samples[i][1]] for i in test]
    predicted = [class_ids[model.predict(samples[i][0])] for i in test]
    report = multiclass_metrics(actual, predicted, len(model.labels))
    report.update(labels=model.labels.copy(), train_indices=train, test_indices=test)
    return model, report


if __name__ == "__main__":
    samples = [
        ("team scores goal", "sports"), ("team wins match", "sports"),
        ("football team goal", "sports"), ("football match scores", "sports"),
        ("python code network", "technology"), ("python neural model", "technology"),
        ("neural network code", "technology"), ("train neural network", "technology"),
    ]
    model, report = evaluate_holdout(samples)
    print("Classes:", report["labels"])
    print("Train/test sizes:", len(report["train_indices"]), len(report["test_indices"]))
    print("Confusion matrix:", report["confusion_matrix"])
    print(f"Test accuracy: {report['accuracy']:.3f}")
    for text in ("team scores", "python neural code"):
        print(f"{text}: {model.predict(text)}")
