import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dual_asr import rerun_correction


class RerunCorrectionTests(unittest.TestCase):
    def test_uses_saved_transcripts_without_loading_asr(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "call.m4a"
            (Path(directory) / "call_model_a.txt").write_text(
                "[00:00] আমি কলকাতা থেকে বলছি\n", encoding="utf-8")
            (Path(directory) / "call_model_b.txt").write_text(
                "[00:00] আমি কোলকাতা থেকে বলছি\n", encoding="utf-8")
            merged = [{"start": 0, "end": 10, "text": "আমি কলকাতা থেকে বলছি"}]
            with patch("text_merge.merge_transcripts", return_value=(merged, [])) as merge, \
                    patch("dual_asr.run_model_a", side_effect=AssertionError("ASR loaded")), \
                    patch("dual_asr.run_model_b", side_effect=AssertionError("ASR loaded")):
                rerun_correction(audio)
            self.assertEqual(merge.call_args.args[0][0]["text"], "আমি কলকাতা থেকে বলছি")
            self.assertEqual(merge.call_args.args[1][0]["text"], "আমি কোলকাতা থেকে বলছি")
            self.assertIn("আমি কলকাতা", (Path(directory) / "call_final.txt").read_text())
            self.assertIn("00:00:00,000 --> 00:00:10,000",
                          (Path(directory) / "call_final.srt").read_text())
            report = json.loads((Path(directory) / "call_quality.json").read_text())
            self.assertEqual(report["merge_status"], "text_model")


if __name__ == "__main__":
    unittest.main()
