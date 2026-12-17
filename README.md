# NLP, ANN and DL

Python practice for natural language processing, neural networks, and deep learning.

## Run the examples

Use Python 3.10 or newer. These examples only need the standard library.

```bash
python nlp/text_preprocessing.py
python -m nlp.word_counts "NLP nlp ANN"
python -m nlp.note_search
python -m nlp.bigram_model
python -m nlp.naive_bayes
python ann/perceptron.py
python -m ann.activations
python -m ann.evaluation
python -m ann.data_split
python -m ann.gradient_descent
python -m ann.xor_network
python -m ann.binary_loss
python -m ann.xor_bce
python -m ann.softmax_loss
python -m ann.softmax_classifier
```

On Windows, you can use `py` instead of `python` if the Python launcher is installed.

## What's included

- **Text preprocessing:** normalize case, whitespace, and apostrophes, then split text into tokens. Includes English and Roman Urdu examples.
- **Word counts:** count repeated tokens after preprocessing. The example prints `nlp: 2` and `ann: 1`.
- **Note search:** rank notes by word-count cosine similarity or TF-IDF, which gives rare terms more weight. TF-IDF uses smoothed document frequencies from the notes and ignores unseen query words. Build a `TfidfIndex(notes)` to reuse the vectors across multiple queries.
- **Bigram model:** count adjacent token pairs within sentences and estimate next-token probabilities from those counts.
- **Naive Bayes:** classify short texts with class priors and smoothed word likelihoods. Log probabilities avoid multiplying many small values. The holdout example learns its vocabulary from training documents only and evaluates the separate test documents.
- **Perceptron:** train on AND and OR truth tables and see the limits of a single linear classifier.
- **Activations:** compare sigmoid, tanh and ReLU; calculate sigmoid and ReLU gradients.
- **Classification evaluation:** calculate binary and multiclass confusion counts, accuracy, precision, recall, F1, macro F1 and support-weighted F1. Undefined metrics are reported as zero.
- **Data splitting:** create reproducible, disjoint train/test index sets while keeping examples of every class in each set.
- **Gradient descent:** fit a line using mean squared error and batch gradients; inspect the loss before and after training.
- **XOR network:** train two tanh hidden units with backpropagation and batch mean squared error. A linear output is thresholded at 0.5 to predict the four XOR labels.
- **Binary loss:** compare binary cross-entropy and squared probability error; compute the cross-entropy gradient directly from logits without taking the logarithm of a rounded probability.
- **XOR with cross-entropy:** reuse the two hidden units, treat the linear output as a logit, and train with binary cross-entropy. The sigmoid converts the logit into a probability.
- **Multiclass loss:** turn logits into class probabilities with softmax, calculate cross-entropy for a target class, and inspect the gradient for each logit. Subtracting the maximum prevents exponential overflow.
- **Softmax classifier:** train a linear model on three classes using batch gradient descent, then evaluate predictions on separate teaching examples.
- **Tests:** check the examples, input validation, and a few useful edge cases.

Run the tests from the repository folder:

```bash
python -m unittest discover -s tests -v
```

## Next steps

Explore larger hidden layers and nonlinear multiclass classification.

The examples use small teaching datasets. Try changing the inputs and checking how the results change.
