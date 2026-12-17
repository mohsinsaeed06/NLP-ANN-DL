"""Multinomial Naive Bayes text classification from word counts."""
from collections import Counter, defaultdict
from math import log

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


if __name__ == "__main__":
    samples = [("team wins match", "sports"), ("football team scores", "sports"),
               ("train neural network", "technology"), ("python network code", "technology")]
    model = NaiveBayes(samples)
    for text in ("team scores", "python neural code"):
        print(f"{text}: {model.predict(text)}")
