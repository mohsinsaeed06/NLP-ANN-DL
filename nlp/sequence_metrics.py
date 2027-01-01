"""Evaluate token sequences from a decoder with exact match and edit distance.

Run with python -m nlp.sequence_metrics. Test with
python -m doctest nlp/sequence_metrics.py. Supply pre-tokenized sentences.
Special tokens count like ordinary words, so remove them consistently
from both sides when evaluating only the generated text.
"""

from nlp.generation import generate
from nlp.seq2seq import DEMO, encode_signal


def _tokens(sentence):
    if isinstance(sentence, (str, bytes)):
        raise ValueError("Pass tokens for each sentence, not raw text")
    return tuple(sentence)


def edit_distance(reference, prediction):
    """Return the minimum number of token insertions, deletions and substitutions.

    Skip matching ends and store two rows of the Levenshtein table for
    the remaining tokens. Each edit costs one in either direction.

    >>> edit_distance(["the", "phone", "looks", "good"], ["phone", "looks", "great"])
    2
    >>> edit_distance([], ["new", "words"])
    2
    >>> edit_distance(["a", "a", "b"], ["a", "b", "b"])
    1
    >>> edit_distance("hello", ["hello"])
    Traceback (most recent call last):
    ...
    ValueError: Pass tokens for each sentence, not raw text
    """
    rows, columns = _tokens(reference), _tokens(prediction)
    if len(columns) > len(rows):
        rows, columns = columns, rows

    # Matching tokens at either end can be kept without spending an edit.
    start = 0
    row_end, col_end = len(rows), len(columns)
    while start < col_end and rows[start] == columns[start]:
        start += 1
    while start < col_end and rows[row_end - 1] == columns[col_end - 1]:
        row_end -= 1
        col_end -= 1
    if start == col_end:
        return row_end - start

    columns = columns[start:col_end]
    previous = list(range(len(columns) + 1))
    for i in range(start, row_end):
        source = rows[i]
        current = [i - start + 1]
        for j, target in enumerate(columns, 1):
            delete = previous[j] + 1
            insert = current[j - 1] + 1
            replace = previous[j - 1] + (source != target)
            current.append(min(delete, insert, replace))
        previous = current
    return previous[-1]


def sequence_metrics(references, predictions):
    """Compute sentence accuracy and corpus word error rate (WER).

    Divide total edits by total reference words. WER can exceed one
    with insertions. Empty references still contribute insertion errors,
    but a corpus with no reference words has no defined WER.

    >>> report = sequence_metrics([["a", "b", "c"], ["d"]], [["a", "b", "c"], []])
    >>> report["exact_match"], report["wer"]
    (0.5, 0.25)
    >>> sequence_metrics([[], ["x"]], [["a", "b"], ["x"]])["wer"]
    2.0
    >>> sequence_metrics([["a"]], [])  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    ...
    ValueError: zip() argument 2 is shorter than argument 1
    >>> sequence_metrics([[]], [[]])
    Traceback (most recent call last):
    ...
    ValueError: Provide at least one reference word
    """
    pairs = matches = words = edits = 0
    for reference, prediction in zip(references, predictions, strict=True):
        reference = _tokens(reference)
        distance = edit_distance(reference, prediction)
        pairs += 1
        matches += distance == 0
        words += len(reference)
        edits += distance
    if not words:
        raise ValueError("Provide at least one reference word")
    return {"sentences": pairs, "reference_words": words, "edits": edits,
            "exact_match": matches / pairs, "wer": edits / words}


if __name__ == "__main__":
    # The toy task labels a neutral signal as "yes" to expose the tie case.
    signals = [[0.2, 1], [0.2, -1], [0, 0]]
    references = [["yes"], ["no"], ["yes"]]
    for width in (1, 3):
        predictions = []
        for signal in signals:
            path = generate(DEMO, encode_signal(signal)[-1], width=width)
            predictions.append(path.tokens[:-1] if path.finished else path.tokens)
        report = sequence_metrics(references, predictions)
        print(f"Beam width {width}  predictions={predictions}")
        print(f"Exact match {report['exact_match']:.1%}  WER {report['wer']:.1%}")
