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

## Follow a sequence through the network

Run these from the repository root. The forward passes use small, supplied
weights so you can reproduce the arithmetic by hand. Only the scalar BPTT
example below trains its recurrent weights.

| Command | What to inspect |
| --- | --- |
| `python -m ann.rnn_bptt` | How the final error updates shared weights through time |
| `python -m ann.recurrent` | Two hidden units reading “the phone looks good” |
| `python -m ann.gru` | Reset gate, update gate, candidate and hidden state |
| `python -m ann.lstm` | The cell state and the hidden output at each step |
| `python -m nlp.attention` | How one query weights three source tokens |
| `python -m nlp.positional_encoding` | Why identical embeddings differ after adding positions |
| `python -m nlp.multihead_attention` | How two heads focus on different input features |
| `python -m nlp.seq2seq` | Teacher forcing, token losses and cross-attention weights |
| `python -m nlp.generation` | Greedy search and beam search on the same decoder |

### Check the first step by hand

In `ann.recurrent`, each row of the weight matrix reads the current input
followed by the previous hidden state. For “the”, that vector is
`[0.1, 0, 0, 0]`. The two row products are 0.06 and −0.01. Applying tanh
elementwise gives approximately `[0.0599, -0.0100]`. Carry both numbers
into the next step for “phone”.

The GRU applies its reset gate **before** the candidate's recurrent
projection. Its update gate is the fraction of the previous state retained,
so `h = z * previous + (1 - z) * candidate`. In the LSTM, the output gate
can hide a value while the cell keeps it for a later step.

### Compare scoring and generation

The toy encoder reads a numeric signal. The decoder predicts a yes/no
answer and an end token. Try this in Python from the repository root.

```python
from nlp.generation import generate
from nlp.seq2seq import DEMO, encode_signal, teacher_forcing

state = encode_signal([0.2, 1])[-1]
rows, loss = teacher_forcing(DEMO, state, ["yes", "<eos>"])
path = generate(DEMO, state)
print([(r.given, r.target) for r in rows])
print(path.tokens, round(loss, 4), round(path.log_probability, 4))
```

Expected output

```text
[('<bos>', 'yes'), ('yes', '<eos>')]
('yes', '<eos>') 0.2973 -0.5945
```

Teacher forcing supplies the preceding reference token. Generation feeds
back the model's own choice. Here the paths agree, so the mean token loss
equals the negative log probability divided by two, before rounding.

Try `[0, 0]` as the input and compare widths 1 and 3. The first step is a
three-way tie. Greedy decoding picks the first vocabulary entry, “yes”.
The wider beam keeps the immediate end token, which wins on total log
probability because another token would lower the score.

Standard unittest discovery includes the sequence examples and their
integration tests. To check the other worked examples as well, run

```bash
python -m doctest ann/gradient_check.py nlp/word2vec_examples.py nlp/skipgram_model.py
```

## Next steps

Explore larger hidden layers and nonlinear multiclass classification.

The examples use small teaching datasets. Try changing the inputs and checking how the results change.
