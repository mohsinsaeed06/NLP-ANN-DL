from collections import Counter
import sys

from .text_preprocessing import tokenize


def word_counts(text):
    return Counter(tokenize(text))


def main():
    text = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "NLP is useful. NLP is fun!"
    for word, count in word_counts(text).most_common():
        print(f"{word}: {count}")


if __name__ == "__main__":
    main()
