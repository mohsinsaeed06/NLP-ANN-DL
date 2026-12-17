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


def search_tfidf(notes, query):
    """Rank notes by TF-IDF cosine similarity, ignoring unseen query terms."""
    documents = [word_counts(note) for note in notes]
    document_frequency = Counter(word for counts in documents for word in counts)
    idf = {word: 1 + log((len(documents) + 1) / (frequency + 1))
           for word, frequency in document_frequency.items()}

    def vector(counts):
        return {word: count * idf[word] for word, count in counts.items()
                if word in idf}

    query_vector = vector(word_counts(query))
    query_norm = sqrt(sum(weight ** 2 for weight in query_vector.values()))
    if not query_norm:
        return []

    results = []
    for i, counts in enumerate(documents):
        weights = vector(counts)
        dot = sum(weight * weights.get(word, 0) for word, weight in query_vector.items())
        if dot:
            norm = sqrt(sum(weight ** 2 for weight in weights.values()))
            results.append((i, dot / (query_norm * norm)))
    return sorted(results, key=lambda item: (-item[1], item[0]))


if __name__ == "__main__":
    notes = ["NLP tokenization", "ANN weights", "NLP word counts"]
    for i, score in search(notes, "NLP word counts"):
        print(f"{score:.3f} {notes[i]}")

    print("\nTF-IDF:")
    notes = ["common common", "rare", "common", "common"]
    for i, score in search_tfidf(notes, "common rare"):
        print(f"{score:.3f} {notes[i]}")
