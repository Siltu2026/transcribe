import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark_correction import benchmark, metrics


class BenchmarkTests(unittest.TestCase):
    def test_wer_cer_and_reference_format(self):
        score = metrics('[00:00] Person 1: আমি কলকাতা থেকে', 'আমি দিল্লি থেকে')
        self.assertAlmostEqual(score['wer'], 1 / 3)
        self.assertGreater(score['cer'], 0)

    def test_srt_speaker_labels_are_not_counted_as_words(self):
        reference = 'Hello। আমি কলকাতা থেকে বলছি।'
        srt = ('1\n00:00:00,760 --> 00:00:01,820\n[Speaker 0] Hello।\n\n'
               '2\n00:00:01,820 --> 00:00:04,620\n[Speaker 1] আমি কলকাতা থেকে বলছি।\n')
        self.assertEqual(metrics(reference, srt)['wer'], 0)

    def test_both_models_are_scored_against_verified_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            comparison = root / 'comparison.json'
            reference = root / 'reference.txt'
            comparison.write_text(json.dumps([{
                'start': 0, 'end': 10,
                'model_a': 'আমি কারমিক থেকে', 'model_b': 'আমি কার্মিক থেকে',
                'spans': [
                    {'kind': 'equal', 'model_a': 'আমি', 'model_b': 'আমি', 'chosen': 'both'},
                    {'kind': 'replace', 'model_a': 'কারমিক', 'model_b': 'কার্মিক', 'chosen': 'A'},
                    {'kind': 'equal', 'model_a': 'থেকে', 'model_b': 'থেকে', 'chosen': 'both'},
                ]
            }], ensure_ascii=False))
            reference.write_text('আমি কার্মিক থেকে', encoding='utf-8')
            def fake_correct(items, a, b, name):
                if name == 'mt5':
                    items[0]['spans'][1]['chosen'] = 'B'
                    return items, {'status': 'complete', 'changed_spans': 1}
                return items, {'status': 'complete', 'changed_spans': 0}
            with patch('benchmark_correction.apply_context_correction', side_effect=fake_correct):
                report = benchmark(comparison, reference)
            self.assertLess(report['correction_models']['mt5']['wer'], report['baseline']['wer'])
            self.assertEqual(report['correction_models']['mbart']['wer'], report['baseline']['wer'])


if __name__ == '__main__':
    unittest.main()
