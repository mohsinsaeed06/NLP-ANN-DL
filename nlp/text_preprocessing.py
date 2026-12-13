"""A small English/Roman Urdu preprocessing example using only Python.

Negations and contractions stay in the tokens. Spelling variants such as
"nhi" and "nahi" remain different; this is a baseline, not a language model.
"""

import re
import sys
import unicodedata


APOSTROPHES = str.maketrans({"’": "'", "‘": "'"})
WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def normalize_text(text: str) -> str:
    """Normalize Unicode, apostrophes, letter case, and whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(APOSTROPHES).casefold()
    return " ".join(text.split())


def tokenize(text: str) -> list[str]:
    """Keep Unicode words/numbers and internal apostrophes; split punctuation."""
    return WORD.findall(normalize_text(text))


def main() -> None:
    text = " ".join(sys.argv[1:]) or (
        "Mujhe NLP pasand hai, lekin ANN mushkil nahi! I don’t give up."
    )
    print("Original:", text)
    print("Normalized:", normalize_text(text))
    print("Tokens:", tokenize(text))


if __name__ == "__main__":
    main()
