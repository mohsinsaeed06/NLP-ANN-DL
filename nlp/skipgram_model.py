"""Train a small Skip-gram Word2Vec model with full softmax, from scratch.

One-hot center words select rows of the input embedding matrix. Dot products
with output vectors form context logits; cross-entropy trains both matrices.
Full softmax is deliberately used for a small teaching corpus, not large-scale
training. Run with python -m nlp.skipgram_model.
Test with python -m doctest nlp/skipgram_model.py.
"""

from math import fsum, hypot, isfinite
from random import Random

from ann.softmax_loss import softmax_cross_entropy
from nlp.word2vec_examples import skipgram_examples


class SkipGram:
    """A two-matrix, bias-free Skip-gram model with SGD."""

    def __init__(self, vocabulary, dimensions=3, seed=42):
        self.words = sorted(set(vocabulary))
        if len(self.words) < 2:
            raise ValueError("Provide at least two distinct words")
        if type(dimensions) is not int or dimensions < 1:
            raise ValueError("dimensions must be a positive integer")
        self.index = {word: i for i, word in enumerate(self.words)}
        rng = Random(seed)
        scale = 0.5 / dimensions
        self.input_weights = [
            [rng.uniform(-scale, scale) for _ in range(dimensions)]
            for _ in self.words
        ]
        self.output_weights = [
            [rng.uniform(-scale, scale) for _ in range(dimensions)]
            for _ in self.words
        ]

    def embedding(self, word):
        """Return a copy of the learned input vector for a known word."""
        return self.input_weights[self.index[word]].copy()

    def nearest_words(self, word, k=5):
        """Rank other input embeddings by cosine, breaking ties by word.

        A zero vector has no direction. Skip zero candidates and reject
        a zero query. If k exceeds the usable vocabulary, return all matches.
        An unknown word raises KeyError, just as in embedding().
        Reject nonfinite components in either the query or a candidate.

        >>> model = SkipGram(["a", "b", "c", "d", "e"], dimensions=2)
        >>> model.input_weights = [[1, 0], [2, 0], [1, 0], [0, 0], [-1, 0]]
        >>> model.nearest_words("a")
        [('b', 1.0), ('c', 1.0), ('e', -1.0)]
        >>> model.nearest_words("a", k=1)
        [('b', 1.0)]
        >>> model.nearest_words("d")
        Traceback (most recent call last):
        ...
        ValueError: A zero embedding has no cosine direction
        >>> model.nearest_words("a", k=0)
        Traceback (most recent call last):
        ...
        ValueError: k must be a positive integer
        >>> model.nearest_words("unknown")
        Traceback (most recent call last):
        ...
        KeyError: 'unknown'
        >>> model.input_weights[:2] = [[1.5e308, 1.5e308], [1e-310, 1e-310]]
        >>> name, score = model.nearest_words("a", k=1)[0]
        >>> name == "b" and abs(score - 1.0) < 1e-12
        True
        >>> model.input_weights[1] = [float("nan"), 1.0]
        >>> model.nearest_words("a")
        Traceback (most recent call last):
        ...
        ValueError: Embedding components must be finite
        >>> model.input_weights[1] = [0.0, float("inf")]
        >>> model.nearest_words("b")
        Traceback (most recent call last):
        ...
        ValueError: Embedding components must be finite
        """
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")

        def unit(row):
            # Clamping a NaN cosine can otherwise turn it into a perfect match.
            if not all(map(isfinite, row)):
                raise ValueError("Embedding components must be finite")
            # Rescale first so even a vector with a huge norm can be used.
            scale = max(map(abs, row))
            if not scale:
                return None
            scaled = [x / scale for x in row]
            norm = hypot(*scaled)
            return [x / norm for x in scaled]

        query = unit(self.embedding(word))
        if query is None:
            raise ValueError("A zero embedding has no cosine direction")
        matches = []
        for other, row in zip(self.words, self.input_weights):
            if other == word:
                continue
            direction = unit(row)
            if direction is None:
                continue
            score = fsum(x * y for x, y in zip(query, direction))
            matches.append((other, max(-1.0, min(1.0, score))))
        matches.sort(key=lambda item: (-item[1], item[0]))
        return matches[:k]

    def _logits(self, center):
        hidden = self.input_weights[self.index[center]]
        return [sum(h * w for h, w in zip(hidden, row))
                for row in self.output_weights]

    def context_probabilities(self, center):
        """Return the model's distribution over possible context words."""
        probabilities, _, _ = softmax_cross_entropy(self._logits(center), 0)
        return dict(zip(self.words, probabilities))

    def pair_loss(self, center, context):
        return softmax_cross_entropy(self._logits(center), self.index[context])[1]

    def train_pair(self, center, context, learning_rate=0.1):
        """Perform one SGD update using gradients at the original weights.

        >>> model = SkipGram(["a", "b", "c"], dimensions=2)
        >>> before = model.pair_loss("a", "b")
        >>> untouched = model.embedding("c")
        >>> _ = model.train_pair("a", "b")
        >>> model.pair_loss("a", "b") < before
        True
        >>> model.embedding("c") == untouched
        True
        """
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        i, j = self.index[center], self.index[context]
        hidden = self.input_weights[i]
        _, loss, errors = softmax_cross_entropy(self._logits(center), j)
        # dL/dh = W_out^T (p - one_hot(context)).
        hidden_gradient = [
            sum(error * row[d] for error, row in zip(errors, self.output_weights))
            for d in range(len(hidden))
        ]
        next_hidden = [h - learning_rate * g
                       for h, g in zip(hidden, hidden_gradient)]
        # dL/dW_out[k,d] = error[k] * hidden[d].
        next_output = [
            [w - learning_rate * error * h for w, h in zip(row, hidden)]
            for row, error in zip(self.output_weights, errors)
        ]
        if not all(isfinite(w) for w in next_hidden + [
                w for row in next_output for w in row]):
            raise ValueError("Weight update overflowed; try a smaller learning rate")
        self.input_weights[i] = next_hidden
        self.output_weights = next_output
        return loss


def fit_skipgram(sentences, window=1, dimensions=3, epochs=100,
                 learning_rate=0.1, seed=42):
    """Train on generated pairs; return the model and mean loss per epoch.

    The loss history includes the untrained model at index zero.

    >>> model, history = fit_skipgram(["i love nlp", "i love ai"], epochs=80)
    >>> len(history)
    81
    >>> history[-1] < history[0]
    True
    >>> probabilities = model.context_probabilities("nlp")
    >>> max(probabilities, key=probabilities.get)
    'love'
    >>> round(sum(model.context_probabilities("i").values()), 10)
    1.0
    >>> len(model.embedding("love"))
    3
    >>> model.embedding("love") == fit_skipgram(["i love nlp", "i love ai"], epochs=80)[0].embedding("love")
    True
    >>> fit_skipgram(["alone", "isolated"])
    Traceback (most recent call last):
    ...
    ValueError: No training pairs; provide sentences with neighboring words
    >>> fit_skipgram(["a b"], epochs=0)
    Traceback (most recent call last):
    ...
    ValueError: epochs must be a positive integer
    """
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    pairs = skipgram_examples(sentences, window)
    if not pairs:
        raise ValueError("No training pairs; provide sentences with neighboring words")
    model = SkipGram((word for pair in pairs for word in pair), dimensions, seed)

    def mean_loss():
        return sum(model.pair_loss(center, context)
                   for center, context in pairs) / len(pairs)

    history = [mean_loss()]
    for _ in range(epochs):
        for center, context in pairs:
            model.train_pair(center, context, learning_rate)
        history.append(mean_loss())
    return model, history


if __name__ == "__main__":
    model, history = fit_skipgram(["i love nlp", "i love ai", "we love nlp"])
    print(f"Mean training loss: {history[0]:.4f} -> {history[-1]:.4f}")
    print("Input embedding for 'nlp':",
          [round(x, 4) for x in model.embedding("nlp")])
    print("Predicted context for 'nlp':")
    for word, probability in sorted(model.context_probabilities("nlp").items(),
                                    key=lambda pair: -pair[1]):
        print(f"  {word}: {probability:.4f}")

    print("Nearest input embeddings to 'nlp' by cosine")
    for word, similarity in model.nearest_words("nlp", k=3):
        print(f"  {word}: {similarity:.4f}")
