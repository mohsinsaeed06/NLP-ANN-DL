"""Estimate next-token probabilities from adjacent word counts."""
from collections import Counter, defaultdict
from math import exp, inf, log

from .text_preprocessing import tokenize

START, END = "<s>", "</s>"


class BigramModel:
    def __init__(self, sentences):
        self.counts = defaultdict(Counter)
        for sentence in sentences:
            words = tokenize(sentence)
            if not words:
                continue
            sequence = [START, *words, END]
            for previous, following in zip(sequence, sequence[1:]):
                self.counts[previous][following] += 1

    def next_tokens(self, previous):
        """Return observed next tokens with their conditional probabilities."""
        counts = self.counts.get(previous, {})
        total = sum(counts.values())
        if not total:
            return []
        return [(word, count / total) for word, count in
                sorted(counts.items(), key=lambda item: (-item[1], item[0]))]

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
            counts = self.counts.get(previous, {})
            count = counts.get(following, 0)
            if not count:
                return -inf
            score += log(count / sum(counts.values()))
        return score

    def perplexity(self, sentences):
        """Return exp(mean negative log probability per predicted token).

        Ignore empty sentences, as in training. An unseen transition in
        this unsmoothed model gives infinite perplexity.
        """
        total, tokens = 0.0, 0
        for sentence in sentences:
            words = tokenize(sentence)
            if words:
                total += self.log_probability(sentence)
                tokens += len(words) + 1  # include the sentence-end token
        if not tokens:
            raise ValueError("Provide at least one nonempty sentence")
        return exp(-total / tokens)


if __name__ == "__main__":
    model = BigramModel(["I like NLP", "I like Python", "I study NLP"])
    for word, probability in model.predict("I"):
        print(f"{word}: {probability:.3f}")
    print("After 'I like':", model.predict("I like"))
    print(f"Training perplexity: {model.perplexity(['I like NLP', 'I like Python', 'I study NLP']):.3f}")
    print("Unseen sentence perplexity:", model.perplexity(["I like math"]))
