import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from transcribe import BENGALI_MODEL, transcribe_audio


class PrimaryModelTests(unittest.TestCase):
    def test_code_switch_model_uses_empty_suppression_and_writes_outputs(self):
        class Model:
            def transcribe(self, audio, **kwargs):
                self.options = kwargs
                words = [SimpleNamespace(start=0.1, end=0.5, word=" আমি"),
                         SimpleNamespace(start=0.6, end=0.9, word=" phone")]
                return iter([SimpleNamespace(words=words)]), None

        model = Model()
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "call.wav"
            audio.write_bytes(b"test")
            with patch("transcribe.decode_audio", return_value=[0.0] * 16000), \
                    patch("transcribe.load_model", return_value=model):
                transcribe_audio(audio, language="bn")
            self.assertEqual(model.options["suppress_tokens"], [])
            self.assertIn("আমি phone", (Path(directory) / "call_final.txt").read_text())
            self.assertIn("আমি phone", (Path(directory) / "call_model_output.txt").read_text())
            self.assertTrue((Path(directory) / "call_final.srt").exists())
            quality = json.loads((Path(directory) / "call_quality.json").read_text())
            self.assertEqual(quality["model"], BENGALI_MODEL)
            self.assertFalse(quality["verified"])


if __name__ == "__main__":
    unittest.main()
