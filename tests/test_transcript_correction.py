import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from transcript_correction import _strict_validate, correct_file, correct_segments, parse_transcript, write_srt_from_decisions


class TranscriptCorrectionTests(unittest.TestCase):
    def test_accepts_localized_substitution_only(self):
        response = {"segment_id": 1, "original": "curmic istiture থেকে বলছি", 
                    "corrected": "Karmick Institute থেকে বলছি", "status": "corrected",
                    "changes": [{"original": "curmic istiture", "corrected": "Karmick Institute",
                                 "reason": "phonetic spelling and institute context", "status": "supported"}]}
        self.assertEqual(_strict_validate(json.dumps(response, ensure_ascii=False), 1,
                                          response["original"])["corrected"], response["corrected"])

    def test_rejects_insertions_unexplained_changes_and_bad_ids(self):
        original = "আমি course দেখছিলাম"
        response = {"segment_id": 1, "original": original, "corrected": "আমি AI course দেখছিলাম",
                    "status": "corrected", "changes": []}
        with self.assertRaises(ValueError):
            _strict_validate(json.dumps(response, ensure_ascii=False), 1, original)
        response.update({"corrected": "আমি courses দেখছিলাম", "changes": [
            {"original": "course", "corrected": "AI course", "reason": "bad", "status": "supported"}]})
        with self.assertRaises(ValueError):
            _strict_validate(json.dumps(response, ensure_ascii=False), 1, original)

    def test_accepts_local_bengali_and_english_corrections_without_script_change(self):
        for original, corrected, source, target in [
                ("আমি একটা coorse করতে চাই", "আমি একটা course করতে চাই", "coorse", "course"),
                ("আপনি কমন আছেন?", "আপনি কেমন আছেন?", "কমন", "কেমন")]:
            response = {"segment_id": 1, "original": original, "corrected": corrected,
                        "status": "corrected", "changes": [{"original": source,
                            "corrected": target, "reason": "clear local correction",
                            "status": "supported"}]}
            self.assertEqual(_strict_validate(json.dumps(response, ensure_ascii=False), 1,
                                              original)["corrected"], corrected)

    def test_accepts_clear_bengali_and_english_inflection_corrections(self):
        for original, corrected, source, target in [
                ("আমি কাজ করে", "আমি কাজ করি", "করে", "করি"),
                ("He work", "He works", "work", "works")]:
            response = {"segment_id": 1, "original": original, "corrected": corrected,
                        "status": "corrected", "changes": [{"original": source,
                            "corrected": target, "reason": "clear inflection correction",
                            "status": "supported"}]}
            self.assertEqual(_strict_validate(json.dumps(response, ensure_ascii=False), 1,
                                              original)["corrected"], corrected)

    def test_rejects_unconfigured_script_conversion(self):
        original = "আমি কলকাতা থেকে"
        response = {"segment_id": 1, "original": original, "corrected": "আমি Kolkata থেকে",
                    "status": "corrected", "changes": [{"original": "কলকাতা",
                        "corrected": "Kolkata", "reason": "translation", "status": "supported"}]}
        with self.assertRaises(ValueError):
            _strict_validate(json.dumps(response, ensure_ascii=False), 1, original)

    def test_rejects_phonetically_unsupported_replacement(self):
        original = "মানে detaice surment ও জানতে চাই"
        response = {"segment_id": 1, "original": original,
                    "corrected": "মানে detected survey ও জানতে চাই", "status": "corrected",
                    "changes": [{"original": "detaice surment", "corrected": "detected survey",
                                 "reason": "spelling correction", "status": "supported"}]}
        with self.assertRaises(ValueError):
            _strict_validate(json.dumps(response, ensure_ascii=False), 1, original)

    def test_uncertain_without_proposal_preserves_text_without_possible_match(self):
        original = "আমি একটা coorse করতে চাই"
        response = {"segment_id": 1, "original": original, "corrected": original,
                    "status": "uncertain", "changes": []}
        result = _strict_validate(json.dumps(response, ensure_ascii=False), 1, original)
        self.assertEqual(result["corrected"], original)
        self.assertEqual(result["status"], "uncertain")
        self.assertNotIn("possible_text", result)

    def test_failed_model_keeps_raw_transcript_and_records_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "call_raw.txt"
            raw.write_text("[00:12] Person 1: curmic istiture থেকে বলছি\n", encoding="utf-8")
            report, output, _ = correct_file(raw, "missing.gguf", output_path=Path(folder) / "call_corrected.txt",
                                             runtime_loader=lambda _: (_ for _ in ()).throw(RuntimeError("offline")))
            self.assertEqual(output.read_text(encoding="utf-8"), raw.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "unavailable")

    def test_srt_rewrite_preserves_segment_timing_and_speaker(self):
        with tempfile.TemporaryDirectory() as folder:
            srt = Path(folder) / "call_raw.srt"
            output = Path(folder) / "call_final.srt"
            srt.write_text("1\n00:00:03,500 --> 00:00:06,000\nPerson 1: curmic istiture\n", encoding="utf-8")
            decision = [{"corrected": "Karmick Institute"}]
            self.assertTrue(write_srt_from_decisions(srt, decision, output))
            contents = output.read_text(encoding="utf-8")
            self.assertIn("00:00:03,500 --> 00:00:06,000", contents)
            self.assertIn("Person 1: Karmick Institute", contents)

    def test_local_model_changes_are_validated_and_bound_to_segment_id(self):
        class Grammar:
            @staticmethod
            def from_json_schema(schema, verbose=False):
                return object()

        class Model:
            def create_chat_completion(self, **kwargs):
                return {"choices": [{"message": {"content": json.dumps({"segments": [{
                    "segment_id": 1, "status": "corrected", "changes": [{
                        "original": "curmic istiture", "corrected": "Karmick Institute",
                        "reason": "close phonetic spelling", "status": "supported"}]}]},
                    ensure_ascii=False)}}]}

        fake_module = SimpleNamespace(LlamaGrammar=Grammar)
        with patch.dict(sys.modules, {"llama_cpp": fake_module}):
            segments = [{"text": "curmic istiture থেকে বলছি", "prefix": "[00:04] Person 1: "}]
            result = correct_segments(segments, Model(), [])
        self.assertEqual(result[0]["corrected"], "Karmick Institute থেকে বলছি")
        self.assertEqual(result[0]["segment_id"], 1)

    def test_unsupported_model_proposal_is_recorded_but_not_applied(self):
        class Grammar:
            @staticmethod
            def from_json_schema(schema, verbose=False):
                return object()

        class Model:
            def create_chat_completion(self, **kwargs):
                return {"choices": [{"message": {"content": json.dumps({"segments": [{
                    "segment_id": 1, "status": "corrected", "changes": [{
                        "original": "detaice surment", "corrected": "detected survey",
                        "reason": "spelling correction", "status": "supported"}]}]},
                    ensure_ascii=False)}}]}

        original = "মানে detaice surment ও জানতে চাই"
        with patch.dict(sys.modules, {"llama_cpp": SimpleNamespace(LlamaGrammar=Grammar)}):
            result = correct_segments([{"text": original}], Model(), [])
        self.assertEqual(result[0]["corrected"], original)
        self.assertEqual(result[0]["status"], "validation_failed")
        self.assertEqual(result[0]["rejected_changes"][0]["corrected"], "detected survey")


if __name__ == "__main__":
    unittest.main()
