"""Check decoder parameters and scoring in the sequence-to-sequence example."""

import unittest

from nlp.generation import generate
from nlp.seq2seq import DEMO, encode_signal, with_attention


class AttentionDecoderTests(unittest.TestCase):
    def test_editing_an_embedding_only_changes_one_decoder(self):
        states = encode_signal([0.2, 1])
        first = with_attention(states)
        second = with_attention(states)
        self.assertIsNot(first.embeddings["<bos>"], DEMO.embeddings["<bos>"])
        first.embeddings["<bos>"][0] = 2
        self.assertEqual(generate(first, states[-1]).tokens, ("<eos>",))
        for decoder in (DEMO, second):
            self.assertEqual(generate(decoder, states[-1]).tokens, ("yes", "<eos>"))

    def test_recurrent_weights_and_bias_are_independent(self):
        states = encode_signal([1])
        first = with_attention(states)
        second = with_attention(states)
        weights, bias = first.recurrent
        for other in (second, DEMO):
            self.assertEqual(first.recurrent, other.recurrent)
            self.assertIsNot(bias, other.recurrent[1])
            for row, other_row in zip(weights, other.recurrent[0]):
                self.assertIsNot(row, other_row)
