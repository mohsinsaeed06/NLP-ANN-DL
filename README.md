# NLP, ANN and Deep Learning

Small Python lessons for studying natural language processing, artificial neural
networks, and deep learning. Each lesson includes a runnable example, a short
explanation in the code, and checks for the behavior it demonstrates.

## Getting started

The initial lessons use only the Python standard library. Python 3.10 or newer
is recommended; no packages need to be installed for these examples.

Run these commands from the repository root:

```bash
python nlp/text_preprocessing.py
python ann/perceptron.py
python -m unittest discover -s tests -v
```

On Windows, `py` can be used in place of `python` when the Python launcher is
installed.

## Lessons

| Area | File | What to explore |
| --- | --- | --- |
| NLP | `nlp/text_preprocessing.py` | Normalize text, split it into tokens, and preserve useful information such as negation. |
| ANN | `ann/perceptron.py` | Learn simple binary decisions with a perceptron and inspect its behavior on AND, OR, and XOR. |
| Checks | `tests/` | Run repeatable examples and edge cases for the lessons. |

## Learning path

1. Text normalization and tokenization.
2. Perceptron predictions and weight updates.
3. Word counts, bag-of-words vectors, and a simple note-search baseline.
4. Evaluation with clearly separated training and test examples.
5. Activation functions, gradients, and a small multilayer network.
6. Compare simple baselines with more advanced models using the same examples.

Deep-learning lessons will be added as the foundations develop. Small connected
improvements, examples, tests, and explanations will extend the project over time.

## How to use a lesson

Run the example, read the function being demonstrated, and change an input before
running it again. Try to predict the result first. The datasets here are small
teaching examples; success on them does not establish performance on real data.

The examples are developed with AI assistance and checked before publication.
Review the code and experiment with it as part of your own practice.
