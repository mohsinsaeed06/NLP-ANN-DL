"""Estimate next-token probabilities from adjacent word counts."""
from collections import Counter, defaultdict
from math import exp, inf, isfinite, log

from nlp.text_preprocessing import tokenize

START, END, UNK = "<s>", "</s>", "<unk>"


class BigramModel:
    """Fit a bigram model with optional add-k smoothing.

    At k=0 the original observed-only predictions are preserved. With
    positive k, every training word, END and one shared UNK bucket get
    pseudo-count k. START is only a conditioning symbol.

    >>> raw = BigramModel(["a b", "a"])
    >>> raw.perplexity(["a c"])
    inf
    >>> model = BigramModel(["a b", "a"], k=1)
    >>> row = dict(model.predict("a"))
    >>> row["b"], row[END], row[UNK], row["a"]
    (0.3333333333333333, 0.3333333333333333, 0.16666666666666666, 0.16666666666666666)
    >>> all(p == 0.25 for _, p in model.predict("unseen"))
    True
    >>> model.log_probability("a cat") == model.log_probability("a dog")
    True
    >>> abs(model.log_probability("a cat") - log(0.5 * (1/6) * 0.25)) < 1e-12
    True
    >>> isfinite(model.perplexity(["a cat"]))
    True
    >>> all(abs(sum(p for _, p in model.predict(prefix)) - 1) < 1e-12
    ...     for prefix in ("", "a", "b", "cat"))
    True
    >>> BigramModel(["example"], k=-1)
    Traceback (most recent call last):
    ...
    ValueError: k must be finite and nonnegative
    """

    def __init__(self, sentences, *, k=0.0):
        if isinstance(k, bool) or not isfinite(k) or k < 0:
            raise ValueError("k must be finite and nonnegative")
        self.k = k
        self.counts = defaultdict(Counter)
        for sentence in sentences:
            words = tokenize(sentence)
            if not words:
                continue
            sequence = [START, *words, END]
            for previous, following in zip(sequence, sequence[1:]):
                self.counts[previous][following] += 1

        self.vocabulary = (set(self.counts) - {START}) | {END, UNK}

    def _distribution(self, previous):
        """Return the observed counts and the scaled additive denominator."""
        counts = self.counts.get(previous, {})
        scale = max(1.0, self.k)
        # Scaling avoids overflow when k is large relative to the counts.
        denominator = sum(counts.values()) / scale + self.k / scale * len(self.vocabulary)
        return counts, scale, denominator

    def next_tokens(self, previous):
        """Rank possible continuations, resolving equal scores alphabetically."""
        counts, scale, denominator = self._distribution(previous)
        if not denominator:
            return []
        choices = self.vocabulary if self.k else counts
        result = [(word, (counts.get(word, 0) + self.k) / scale / denominator)
                  for word in choices]
        return sorted(result, key=lambda item: (-item[1], item[0]))

    def predict(self, prefix):
        """Predict from the last normalized token, or sentence start."""
        words = tokenize(prefix)
        return self.next_tokens(words[-1] if words else START)

    def log_probability(self, sentence):
        """Sum log probabilities, including the transition to sentence end."""
        words = tokenize(sentence)
        sequence = [START, *words, END]
        score = 0.0
        for previous, following in zip(sequence, sequence[1:]):
            counts, scale, denominator = self._distribution(previous)
            if following not in self.vocabulary:
                following = UNK
            count = counts.get(following, 0) + self.k
            if not count:
                return -inf
            score += log(count) - log(scale) - log(denominator)
        return score

    def perplexity(self, sentences):
        """Return exp(mean negative log probability per predicted token).

        Ignore empty sentences, as in training. When k is zero, an unseen
        transition gives infinite perplexity.
        """
        total, tokens = 0.0, 0
        for sentence in sentences:
            words = tokenize(sentence)
            if words:
                total += self.log_probability(sentence)
                tokens += len(words) + 1  # include the sentence-end token
        if not tokens:
            raise ValueError("Provide at least one nonempty sentence")
        try:
            return exp(-total / tokens)
        except OverflowError:
            return inf


if __name__ == "__main__":
    model = BigramModel(["I like NLP", "I like Python", "I study NLP"])
    for word, probability in model.predict("I"):
        print(f"{word}: {probability:.3f}")
    print("After 'I like':", model.predict("I like"))
    print(f"Training perplexity: {model.perplexity(['I like NLP', 'I like Python', 'I study NLP']):.3f}")
    print("Unseen sentence perplexity:", model.perplexity(["I like math"]))

    smoothed = BigramModel(["I like NLP", "I like Python", "I study NLP"], k=0.5)
    print("With add-0.5 smoothing:", smoothed.perplexity(["I like math"]))
