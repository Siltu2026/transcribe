import unittest
import tempfile
from pathlib import Path

import sentencepiece as spm
from unittest.mock import patch

from dual_asr import normalized, reconcile_chunk
from context_correction import SentencePieceMT5, apply_context_correction, sentence_context, text_from_spans


class CorrectionTests(unittest.TestCase):
    def test_mt5_sentencepiece_ids_and_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'training.txt').write_text('আমি কলকাতা থেকে বলছি।\n' * 20, encoding='utf-8')
            spm.SentencePieceTrainer.train(
                input=str(root / 'training.txt'), model_prefix=str(root / 'spiece'),
                vocab_size=32, hard_vocab_limit=False,
                pad_id=0, eos_id=1, unk_id=2, bos_id=-1, minloglevel=2,
            )
            tokenizer = SentencePieceMT5(root / 'spiece.model')
            encoded = tokenizer('আমি কলকাতা থেকে বলছি।')
            self.assertEqual(encoded['input_ids'][0, -1].item(), 1)
            self.assertEqual(tokenizer.decode(encoded['input_ids'][0]), 'আমি কলকাতা থেকে বলছি।')

    def test_bengali_diacritics_are_real_differences(self):
        self.assertNotEqual(normalized('কারমিক'), normalized('কার্মিক'))

    def test_full_sentence_and_neighbor_context(self):
        chunks = [{'text': 'আগের বাক্য শেষ।'},
                  {'text': 'আমি কলকাতা থেকে বলছি।'},
                  {'text': 'পরের বাক্য শুরু।'}]
        self.assertEqual(sentence_context(chunks, 1),
                         'আগের বাক্য শেষ। আমি কলকাতা থেকে বলছি। পরের বাক্য শুরু।')

    def test_model_can_only_choose_existing_candidate_and_preserves_agreement(self):
        a = [{'start': 0.0, 'end': 10.0, 'text': 'আমি কারমিক থেকে বলছি।', 'avg_logprob': -0.2}]
        b = [{'start': 0.0, 'end': 10.0, 'text': 'আমি কার্মিক থেকে বলছি।'}]
        _, spans = reconcile_chunk(a[0], b[0])
        comparisons = [{'start': 0.0, 'end': 10.0, 'spans': spans}]
        with patch('context_correction.generate_correction',
                   return_value=('আমি কার্মিক থেকে বলছি। নতুন অপ্রাসঙ্গিক শব্দ', None)):
            comparisons, report = apply_context_correction(
                comparisons, a, b, 'mt5', loader=lambda name: (object(), object()))
        self.assertEqual(report['changed_spans'], 1)
        self.assertEqual(text_from_spans(comparisons[0]['spans']),
                         'আমি কার্মিক থেকে বলছি।')
        self.assertTrue(any(span['chosen'] == 'both' for span in comparisons[0]['spans']))


if __name__ == '__main__':
    unittest.main()
