"""A small English/Roman Urdu preprocessing example using only Python.

Negations and contractions stay in the tokens. Spelling variants such as
"nhi" and "nahi" remain different; this is a baseline, not a language model.
"""

import sys
import unicodedata


APOSTROPHES = str.maketrans({"’": "'", "‘": "'"})


def normalize_text(text: str) -> str:
    """Normalize Unicode, apostrophes, letter case, and whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(APOSTROPHES).casefold()
    return " ".join(text.split())


def tokenize(text: str) -> list[str]:
    """Keep words, attached marks and internal apostrophes."""
    text = normalize_text(text)
    words = []
    word = []
    for i, char in enumerate(text):
        if char.isalnum():
            word.append(char)
        elif word and unicodedata.category(char).startswith("M"):
            word.append(char)
        elif word and char == "'" and i + 1 < len(text) and text[i + 1].isalnum():
            word.append(char)
        elif word:
            words.append("".join(word))
            word = []
    if word:
        words.append("".join(word))
    return words


def main() -> None:
    text = " ".join(sys.argv[1:]) or (
        "Mujhe NLP pasand hai, lekin ANN mushkil nahi! I don’t give up."
    )
    print("Original:", text)
    print("Normalized:", normalize_text(text))
    print("Tokens:", tokenize(text))


if __name__ == "__main__":
    main()
