import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import sys
import types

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

    def test_correction_failure_preserves_automatic_final(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "call.wav"
            audio.write_bytes(b"placeholder")
            a_chunks = [{"start": 0.0, "end": 10.0, "text": "আমি কলকাতা থেকে", "avg_logprob": -0.2}]
            b_chunks = [{"start": 0.0, "end": 10.0, "text": "আমি কলকাতা থেকে", "score": None}]
            with patch.object(dual_asr, "decode_audio", return_value=[0] * 16000), \
                 patch.object(dual_asr, "run_model_a", return_value=a_chunks), \
                 patch.object(dual_asr, "run_model_b", return_value=b_chunks), \
                 patch('context_correction.apply_context_correction', side_effect=RuntimeError('offline')):
                report = dual_asr.run_pipeline(audio)
            self.assertEqual(report['correction_status'], 'unavailable')
            self.assertIn('আমি কলকাতা থেকে', (Path(directory) / 'call_final.txt').read_text())

    def test_public_onnx_model_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bn").mkdir()
            (root / "bn" / "model.int8.onnx").write_bytes(b"stub")
            (root / "tokens.txt").write_text("stub")
            class Stream:
                def __init__(self):
                    self.result = SimpleNamespace(text="নমস্কার")
                def accept_waveform(self, sample_rate, audio):
                    self.sample_rate, self.audio = sample_rate, audio
            recognizer = SimpleNamespace(create_stream=Stream, decode_stream=lambda stream: None)
            fake = types.ModuleType("sherpa_onnx")
            fake.OfflineRecognizer = SimpleNamespace(from_nemo_ctc=lambda **kwargs: recognizer)
            with patch.dict(sys.modules, {"sherpa_onnx": fake}):
                output = dual_asr.run_model_b(np.zeros(16000, dtype=np.float32), str(root))
            self.assertEqual(output[0]["text"], "নমস্কার")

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

    def test_complete_two_model_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "call.wav"
            audio.write_bytes(b"placeholder")
            a_chunks = [{"start": 0.0, "end": 10.0, "text": "আমি ০০০ কলকাতা থেকে", "avg_logprob": -0.2}]
            b_chunks = [{"start": 0.0, "end": 10.0, "text": "আমি ফোন কলকাতা থেকে", "score": None}]
            with patch.object(dual_asr, "decode_audio", return_value=[0] * 16000), \
                 patch.object(dual_asr, "run_model_a", return_value=a_chunks), \
                 patch.object(dual_asr, "run_model_b", return_value=b_chunks):
                report = dual_asr.run_pipeline(audio, correction_model="none")
            self.assertEqual(report["merge_status"], "two_model")
            self.assertIn("আমি ফোন কলকাতা থেকে", (Path(directory) / "call_final.txt").read_text())
            self.assertIn("আমি ০০০", (Path(directory) / "call_model_a.txt").read_text())
            self.assertIn("আমি ফোন", (Path(directory) / "call_model_b.txt").read_text())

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
                 patch.object(dual_asr, "run_model_a", return_value=a_chunks), \
                 patch.object(dual_asr, "run_model_b", return_value=b_chunks), \
                 patch.object(dual_asr, "find_speakers", return_value=turns):
                report = dual_asr.run_pipeline(audio, speakers=2, correction_model="none")
            transcript = (Path(directory) / "call_final.txt").read_text()
            self.assertIn("Person 1: Hello আমি", transcript)
            self.assertIn("Person 2: বলছি", transcript)
            self.assertEqual(report["speaker_status"], "complete")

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
