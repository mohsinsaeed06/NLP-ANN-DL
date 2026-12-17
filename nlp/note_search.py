from collections import Counter
from math import log, sqrt

from .word_counts import word_counts


def search(notes, query):
    """Rank notes by cosine similarity of word counts."""
    q = word_counts(query)
    q_norm = sum(v * v for v in q.values()) ** 0.5
    if not q_norm:
        return []
    results = []
    for i, note in enumerate(notes):
        counts = word_counts(note)
        dot = sum(v * counts[word] for word, v in q.items())
        if dot:
            norm = sum(v * v for v in counts.values()) ** 0.5
            results.append((i, dot / (q_norm * norm)))
    return sorted(results, key=lambda item: (-item[1], item[0]))


class TfidfIndex:
    """Build document vectors once, then reuse them for multiple queries."""

    def __init__(self, notes):
        documents = [word_counts(note) for note in notes]
        frequency = Counter(word for counts in documents for word in counts)
        self.idf = {word: 1 + log((len(documents) + 1) / (count + 1))
                    for word, count in frequency.items()}
        self._vectors = [self._vector(counts) for counts in documents]
        self._norms = [self._norm(vector) for vector in self._vectors]

    def _vector(self, counts):
        return {word: count * self.idf[word] for word, count in counts.items()
                if word in self.idf}

    @staticmethod
    def _norm(vector):
        return sqrt(sum(weight ** 2 for weight in vector.values()))

    def search(self, query):
        """Rank by TF-IDF cosine similarity, ignoring unseen query terms."""
        query_vector = self._vector(word_counts(query))
        query_norm = self._norm(query_vector)
        if not query_norm:
            return []

        results = []
        for i, (weights, norm) in enumerate(zip(self._vectors, self._norms)):
            dot = sum(weight * weights.get(word, 0)
                      for word, weight in query_vector.items())
            if dot:
                results.append((i, dot / (query_norm * norm)))
        return sorted(results, key=lambda item: (-item[1], item[0]))


def search_tfidf(notes, query):
    """Convenience function for a single query."""
    return TfidfIndex(notes).search(query)


if __name__ == "__main__":
    notes = ["NLP tokenization", "ANN weights", "NLP word counts"]
    for i, score in search(notes, "NLP word counts"):
        print(f"{score:.3f} {notes[i]}")

    print("\nTF-IDF:")
    notes = ["common common", "rare", "common", "common"]
    index = TfidfIndex(notes)
    for i, score in index.search("common rare"):
        print(f"{score:.3f} {notes[i]}")
    print("Second query:", index.search("rare"))
