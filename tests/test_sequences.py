"""Check state transitions, token scoring and generation together."""

import doctest
import unittest
from dataclasses import replace
from math import log, tanh

from ann import gru, lstm, recurrent, rnn_bptt
from nlp import attention, generation, multihead_attention, positional_encoding, seq2seq
from nlp.generation import generate
from nlp.seq2seq import DEMO, encode_signal, teacher_forcing, with_attention


def load_tests(loader, tests, pattern):
    """Run the sequence examples as part of standard unittest discovery."""
    for module in (recurrent, rnn_bptt, gru, lstm, attention,
                   multihead_attention, positional_encoding, seq2seq, generation):
        tests.addTests(doctest.DocTestSuite(module))
    return tests


class RecurrentTests(unittest.TestCase):
    def test_one_unit_matches_scalar_recurrence(self):
        inputs = [0.2, -0.4, 0.8]
        scalar = rnn_bptt.hidden_states(inputs, [0.3, 0.5, -0.1])
        states = recurrent.encode(([x] for x in inputs), [0], ([[0.3, 0.5]], [-0.1]))
        self.assertEqual([row[0] for row in states], scalar[1:])

    def test_gru_resets_before_mixing_hidden_units(self):
        # Reset multipliers 0.25 and 0.75 precede a swap of the units.
        zeros = [[0, 0, 0], [0, 0, 0]]
        previous = [0.4, -0.8]
        step = gru.gru_step([0], previous, reset=(zeros, [-log(3), log(3)]),
                            update=(zeros, [0, 0]),
                            candidate=([[0, 0, 1], [0, 1, 0]], [0, 0]))
        self.assertAlmostEqual(step.hidden[0], 0.2 + 0.5 * tanh(-0.6))
        self.assertAlmostEqual(step.hidden[1], -0.4 + 0.5 * tanh(0.1))
        self.assertEqual(previous, [0.4, -0.8])

    def test_lstm_can_read_memory_after_hiding_it(self):
        on, off = ([[0, 0]], [1000]), ([[0, 0]], [-1000])
        first = lstm.lstm_step([1], [0], [0], forget=off, write=on,
                               output=off, candidate=([[1, 0]], [0]))
        second = lstm.lstm_step([0], first.hidden, first.cell, forget=on,
                                write=off, output=on, candidate=off)
        self.assertEqual(first.hidden, [0])
        self.assertEqual(second.hidden, [tanh(tanh(1))])

    def test_rejects_shape_errors_and_overflow(self):
        with self.assertRaisesRegex(ValueError, "hidden state width"):
            recurrent.rnn_step([1], [0, 0], ([[1, 0, 0]], [0]))
        with self.assertRaisesRegex(ValueError, "finite"):
            recurrent.rnn_step([1e308], [0], ([[2, 0]], [0]))


class BatchMeanTests(unittest.TestCase):
    def test_repeating_one_sample_preserves_its_loss_and_gradient(self):
        parameters = [0.0, 0.0, 0.0]
        for sample in (([1.0], 1e154), ([1e308], 1.0), ([5e-324], 1.0)):
            with self.subTest(sample=sample):
                expected = rnn_bptt.loss_and_gradient(*sample, parameters)
                result = rnn_bptt.batch_loss_and_gradient([sample] * 4, parameters)
                self.assertEqual(result, expected)

    def test_opposing_gradients_retain_the_small_residual(self):
        inputs = [1e308, 1e308, 5.0, -1e308, -1e308]
        samples = [([x], 1.0) for x in inputs]
        for order in (samples, reversed(samples)):
            loss, gradients = rnn_bptt.batch_loss_and_gradient(order, [0, 0, 0])
            self.assertEqual(loss, 0.5)
            self.assertEqual(gradients, [-1.0, 0.0, -1.0])

    def test_invalid_batch_or_individual_loss_is_rejected(self):
        for samples in ([], [([1.0], 1e308)], [([1e308], 2.0)]):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                rnn_bptt.batch_loss_and_gradient(samples, [0, 0, 0])


class DecodingTests(unittest.TestCase):
    def test_teacher_forcing_uses_reference_after_wrong_prediction(self):
        state = encode_signal([1])[-1]
        decoder = replace(DEMO, embeddings={"<bos>": [0], "no": [-1], "yes": [1]})
        trace, _ = teacher_forcing(decoder, state, ["no", "<eos>"])
        self.assertGreater(trace[0].probabilities[0], trace[0].probabilities[1])
        self.assertLess(trace[1].probabilities[2], 0.1)

    def test_generated_path_score_matches_teacher_forcing(self):
        for signal, expected in (([0.2, 1], "yes"), ([0.2, -1], "no")):
            states = encode_signal(signal)
            for decoder in (DEMO, with_attention(states)):
                with self.subTest(signal=signal, decoder=type(decoder).__name__):
                    path = generate(decoder, states[-1], width=2)
                    self.assertTrue(path.finished)
                    self.assertEqual(path.tokens, (expected, "<eos>"))
                    rows, mean_loss = teacher_forcing(decoder, states[-1], path.tokens)
                    self.assertAlmostEqual(path.log_probability, -len(rows) * mean_loss)

    def test_beam_can_retain_a_better_early_end(self):
        greedy = generate(DEMO, [0, 0])
        beam = generate(DEMO, [0, 0], width=3)
        self.assertGreater(beam.log_probability, greedy.log_probability)
        self.assertEqual(beam.tokens, ("<eos>",))
        self.assertAlmostEqual(beam.log_probability, -log(3))

    def test_masked_source_cannot_influence_logits(self):
        states = encode_signal([1, -1])
        padded = states + [[1e6, -1e6]]
        plain = with_attention(states).step("<bos>", states[-1])
        masked = with_attention(padded, [True, True, False])
        self.assertEqual(plain, masked.step("<bos>", states[-1]))
        with self.assertRaisesRegex(ValueError, "allowed key"):
            with_attention(states, [False, False]).step("<bos>", states[-1])

    def test_rejects_missing_tokens_and_mismatched_readout(self):
        with self.assertRaisesRegex(ValueError, "Unknown target"):
            teacher_forcing(DEMO, [0, 0], ["maybe"])
        with self.assertRaisesRegex(ValueError, "End token"):
            generate(DEMO, [0, 0], end="stop")
        with self.assertRaisesRegex(ValueError, "one output logit"):
            generate(replace(DEMO, readout=([[1, 0]], [0])), [0, 0])
