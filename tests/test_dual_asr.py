import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

import dual_asr


class MergeTests(unittest.TestCase):
    def test_agreement_and_degenerate_replacement(self):
        a = {"text": "আমি ০০০ কলকাতা থেকে", "avg_logprob": -0.2}
        b = {"text": "আমি ফোন কলকাতা থেকে"}
        text, spans = dual_asr.reconcile_chunk(a, b)
        self.assertEqual(text, "আমি ফোন কলকাতা থেকে")
        self.assertEqual([span["confidence"] for span in spans], ["high", "low", "high"])
        self.assertEqual(spans[1]["chosen"], "B")

    def test_keyword_match_breaks_asr_candidate_tie_without_inserting_text(self):
        text, spans = dual_asr.reconcile_chunk(
            {"text": "আমি কোর্স", "avg_logprob": -0.2},
            {"text": "আমি course"},
        )
        self.assertEqual(text, "আমি course")
        self.assertEqual(spans[-1]["chosen"], "B")
        self.assertIn("configured keywords", spans[-1]["reason"])

    def test_correction_failure_preserves_automatic_final(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "call.wav"
            audio.write_bytes(b"placeholder")
            a_chunks = [{"start": 0.0, "end": 10.0, "text": "আমি কলকাতা থেকে", "avg_logprob": -0.2}]
            b_chunks = [{"start": 0.0, "end": 10.0, "text": "আমি কলকাতা থেকে", "score": None}]
            with patch.object(dual_asr, "decode_audio", return_value=[0] * 16000), \
                 patch.object(dual_asr, "run_model_b", return_value=a_chunks), \
                 patch.object(dual_asr, "run_model_a", return_value=b_chunks), \
                 patch('context_correction.apply_context_correction', side_effect=RuntimeError('offline')):
                report = dual_asr.run_pipeline(audio)
            self.assertEqual(report['correction_status'], 'unavailable')
            self.assertIn('আমি কলকাতা থেকে', (Path(directory) / 'call_final.txt').read_text())

    def test_hima_adapter_uses_mixed_bengali_and_english_style(self):
        model = SimpleNamespace(transcribe=lambda audio, **kwargs: "আমি course করব")
        with patch.object(dual_asr, "load_hima", return_value=model):
            output = dual_asr.run_model_b(np.zeros(16000, dtype=np.float32), "local-hima")
        self.assertEqual(output[0]["text"], "আমি course করব")
        self.assertEqual(output[0]["start"], 0.0)
        self.assertEqual(output[0]["end"], 1.0)

    def test_speaker_labels_follow_turns(self):
        final = {"start": 0.0, "end": 10.0, "text": "হ্যালো আমি বলছি"}
        a = {**final, "words": [
            {"time": 1.0, "text": "হ্যালো"},
            {"time": 2.0, "text": "আমি"},
            {"time": 7.0, "text": "বলছি"},
        ]}
        turns = [(0.0, 5.0, "Person 1"), (5.0, 10.0, "Person 2")]
        lines = dual_asr.label_chunk(final, a, turns)
        self.assertEqual([line["text"] for line in lines],
                         ["Person 1: হ্যালো আমি", "Person 2: বলছি"])

    def test_speaker_labels_use_secondary_timestamps_when_primary_has_none(self):
        final = {"start": 0.0, "end": 10.0, "text": "হ্যালো আমি বলছি"}
        primary = {**final, "words": []}
        timed_candidate = {**final, "text": "হ্যালো আমি বলছি", "words": [
            {"time": 1.0, "text": "হ্যালো"},
            {"time": 2.0, "text": "আমি"},
            {"time": 7.0, "text": "বলছি"},
        ]}
        turns = [(0.0, 5.0, "Person 1"), (5.0, 10.0, "Person 2")]
        lines = dual_asr.label_chunk(final, primary, turns, timed_candidate)
        self.assertEqual([line["text"] for line in lines],
                         ["Person 1: হ্যালো আমি", "Person 2: বলছি"])

    def test_short_gap_uses_nearest_speaker_instead_of_unknown(self):
        turns = [(0.0, 10.0, "Person 1"), (12.0, 14.0, "Person 2")]
        self.assertEqual(dual_asr.speaker_at(11.2, turns), "Person 2")

    def test_boundary_gap_keeps_last_word_with_previous_speaker(self):
        turns = [(0.0, 12.7, "Person 1"), (13.4, 20.0, "Person 2")]
        self.assertEqual(dual_asr.speaker_at(13.0, turns), "Person 1")

    def test_adjacent_same_speaker_turns_are_joined(self):
        lines = dual_asr.merge_adjacent_speaker_lines([
            {"start": 6.0, "text": "Person 2: আমি বলছি"},
            {"start": 10.0, "text": "Person 2: একটি course"},
            {"start": 12.0, "text": "Person 1: হ্যাঁ"},
        ])
        self.assertEqual([line["text"] for line in lines], [
            "Person 2: আমি বলছি একটি course", "Person 1: হ্যাঁ",
        ])

    def test_complete_two_model_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "call.wav"
            audio.write_bytes(b"placeholder")
            a_chunks = [{"start": 0.0, "end": 10.0, "text": "আমি ০০০ কলকাতা থেকে", "avg_logprob": -0.2}]
            b_chunks = [{"start": 0.0, "end": 10.0, "text": "আমি ফোন কলকাতা থেকে", "score": None}]
            with patch.object(dual_asr, "decode_audio", return_value=[0] * 16000), \
                 patch.object(dual_asr, "run_model_b", return_value=a_chunks), \
                 patch.object(dual_asr, "run_model_a", return_value=b_chunks):
                report = dual_asr.run_pipeline(audio, correction_model="none")
            self.assertEqual(report["merge_status"], "two_model")
            self.assertIn("আমি ফোন কলকাতা থেকে", (Path(directory) / "call_final.txt").read_text())
            self.assertIn("আমি ০০০", (Path(directory) / "call_model_a.txt").read_text())
            self.assertIn("আমি ফোন", (Path(directory) / "call_model_b.txt").read_text())
            self.assertIn("00:00:00,000 --> 00:00:10,000",
                          (Path(directory) / "call_final.srt").read_text())

    def test_pipeline_writes_speaker_labeled_final(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "call.wav"
            audio.write_bytes(b"placeholder")
            a_chunks = [{"start": 0.0, "end": 10.0, "text": "হ্যালো আমি বলছি", "avg_logprob": -0.2,
                         "words": [{"time": 1.0, "text": "হ্যালো"}, {"time": 2.0, "text": "আমি"},
                                   {"time": 7.0, "text": "বলছি"}]}]
            b_chunks = [{"start": 0.0, "end": 10.0, "text": "হ্যালো আমি বলছি", "score": None}]
            turns = [(0.0, 5.0, "Person 1"), (5.0, 10.0, "Person 2")]
            with patch.object(dual_asr, "decode_audio", return_value=[0] * 16000), \
                 patch.object(dual_asr, "run_model_b", return_value=a_chunks), \
                 patch.object(dual_asr, "run_model_a", return_value=b_chunks), \
                 patch.object(dual_asr, "find_speakers", return_value=turns):
                report = dual_asr.run_pipeline(audio, speakers=2, correction_model="none")
            transcript = (Path(directory) / "call_final.txt").read_text()
            self.assertIn("Person 1: হ্যালো আমি", transcript)
            self.assertIn("Person 2: বলছি", transcript)
            self.assertEqual(report["speaker_status"], "complete")
            self.assertIn("Person 2: বলছি", (Path(directory) / "call_final.srt").read_text())

    def test_fallback_still_generates_final_and_reports_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "call.wav"
            audio.write_bytes(b"placeholder")
            a_chunks = [{"start": 0.0, "end": 10.0, "text": "আমি ফোন করছি", "avg_logprob": -0.2}]
            with patch.object(dual_asr, "decode_audio", return_value=[0] * 16000), \
                 patch.object(dual_asr, "run_model_a", return_value=a_chunks), \
                 patch.object(dual_asr, "run_model_b", side_effect=OSError("model unavailable")):
                report = dual_asr.run_pipeline(audio, correction_model="none")
            self.assertEqual(report["merge_status"], "model_a_fallback")
            self.assertIn("আমি ফোন করছি", (Path(directory) / "call_final.txt").read_text())
            self.assertEqual((Path(directory) / "call_model_b.txt").read_text(), "")
            self.assertTrue((Path(directory) / "call_comparison.json").exists())


if __name__ == "__main__":
    unittest.main()
