"""Generate the positive training examples used by CBOW and Skip-gram.

This is the data preparation stage of Word2Vec, not embedding training.
Run with python -m nlp.word2vec_examples.
Test with python -m doctest nlp/word2vec_examples.py.
"""

from nlp.text_preprocessing import tokenize


def cbow_examples(sentences, window=2):
    """Return (context tuple, target token) examples in corpus order.

    Each sentence is tokenized separately. Context is clipped at sentence
    boundaries, and positions with no neighbors are skipped.

    >>> cbow_examples(["I love NLP", "AI"], window=1)
    [(('love',), 'i'), (('i', 'nlp'), 'love'), (('love',), 'nlp')]
    >>> cbow_examples(["a a b"], window=2)[1]
    (('a', 'b'), 'a')
    >>> cbow_examples(["", "alone"])
    []
    >>> cbow_examples(["a b"], window=0)
    Traceback (most recent call last):
    ...
    ValueError: window must be a positive integer
    """
    if type(window) is not int or window < 1:
        raise ValueError("window must be a positive integer")
    examples = []
    for sentence in sentences:
        tokens = tokenize(sentence)
        for i, target in enumerate(tokens):
            left = tokens[max(0, i - window):i]
            right = tokens[i + 1:i + window + 1]
            context = tuple(left + right)
            if context:
                examples.append((context, target))
    return examples


def skipgram_examples(sentences, window=2):
    """Return (center token, context token) pairs, preserving repetition.

    >>> skipgram_examples(["I love NLP", "AI helps"], window=1)
    [('i', 'love'), ('love', 'i'), ('love', 'nlp'), ('nlp', 'love'), ('ai', 'helps'), ('helps', 'ai')]
    >>> skipgram_examples(["a a"], window=1)
    [('a', 'a'), ('a', 'a')]
    >>> skipgram_examples(["one"])
    []
    >>> len(skipgram_examples(["a b c"], window=2))
    6
    """
    return [(target, neighbor)
            for context, target in cbow_examples(sentences, window)
            for neighbor in context]


if __name__ == "__main__":
    sentences = ["I love natural language processing", "NLP helps computers"]
    print("CBOW: context -> center")
    for context, target in cbow_examples(sentences, window=1):
        print(f"{context} -> {target}")
    print("\nSkip-gram: center -> context")
    for center, neighbor in skipgram_examples(sentences, window=1):
        print(f"{center} -> {neighbor}")
