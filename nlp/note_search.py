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


if __name__ == "__main__":
    notes = ["NLP tokenization", "ANN weights", "NLP word counts"]
    for i, score in search(notes, "NLP word counts"):
        print(f"{score:.3f} {notes[i]}")
