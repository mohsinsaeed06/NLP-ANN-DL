from collections import Counter
from math import fsum, gcd, log, sqrt

from .word_counts import word_counts


def _reduced_counts(text, vocabulary=None):
    """Give proportional word counts the same integer representation."""
    counts = word_counts(text)
    if vocabulary is not None:
        counts = Counter({word: n for word, n in counts.items() if word in vocabulary})
    # Cosine ignores overall scale. Remove it before rounding the norms.
    factor = gcd(*counts.values())
    if factor > 1:
        for word in counts:
            counts[word] //= factor
    return counts


def search(notes, query):
    """Rank notes by cosine similarity of word counts."""
    q = _reduced_counts(query)
    q_norm = sum(v * v for v in q.values()) ** 0.5
    if not q_norm:
        return []
    results = []
    for i, note in enumerate(notes):
        counts = _reduced_counts(note)
        dot = sum(v * counts[word] for word, v in q.items())
        if dot:
            norm = sum(v * v for v in counts.values()) ** 0.5
            results.append((i, dot / (q_norm * norm)))
    return sorted(results, key=lambda item: (-item[1], item[0]))


class TfidfIndex:
    """Index note IDs by term so queries only score notes with a match."""

    def __init__(self, notes):
        documents = [_reduced_counts(note) for note in notes]
        self._postings = {}
        for i, counts in enumerate(documents):
            for word in counts:
                self._postings.setdefault(word, []).append(i)
        self.idf = {word: 1 + log((len(documents) + 1) / (len(ids) + 1))
                    for word, ids in self._postings.items()}
        self._vectors = [self._vector(counts) for counts in documents]
        self._norms = [self._norm(vector) for vector in self._vectors]

    def _vector(self, counts):
        return {word: count * self.idf[word] for word, count in counts.items()}

    @staticmethod
    def _norm(vector):
        return sqrt(fsum(weight ** 2 for weight in vector.values()))

    def search(self, query):
        """Rank by TF-IDF cosine similarity, ignoring unseen query terms."""
        query_vector = self._vector(_reduced_counts(query, self.idf))
        query_norm = self._norm(query_vector)
        if not query_norm:
            return []

        matches = {i for word in query_vector for i in self._postings[word]}
        results = []
        for i in matches:
            weights = self._vectors[i]
            dot = fsum(weight * weights.get(word, 0)
                       for word, weight in query_vector.items())
            results.append((i, dot / (query_norm * self._norms[i])))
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
