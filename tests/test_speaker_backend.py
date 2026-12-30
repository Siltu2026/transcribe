import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import speaker_backend


class SpeakerBackendTests(unittest.TestCase):
    def test_download_and_extract_expected_files(self):
        with tempfile.TemporaryDirectory() as directory:
            def fake_download(url, target):
                if target.name.endswith('.bz2'):
                    with tarfile.open(target, 'w:bz2') as archive:
                        data = b'model'
                        info = tarfile.TarInfo('speaker/model.onnx')
                        info.size = len(data)
                        archive.addfile(info, io.BytesIO(data))
                else:
                    target.write_bytes(b'embedding')
            with patch.object(speaker_backend, 'download', side_effect=fake_download):
                segmentation, embedding = speaker_backend.ensure_models(directory)
            self.assertEqual(segmentation.read_bytes(), b'model')
            self.assertEqual(embedding.read_bytes(), b'embedding')

    def test_sherpa_turns_become_person_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / 'segmentation.onnx'
            embedding = Path(directory) / 'embedding.onnx'
            model.write_bytes(b'model')
            embedding.write_bytes(b'embedding')
            config = SimpleNamespace(validate=lambda: True)
            result = [SimpleNamespace(start=0.0, end=1.0, speaker=4),
                      SimpleNamespace(start=1.0, end=2.0, speaker=7)]
            detector = SimpleNamespace(sample_rate=16000,
                                       process=lambda audio: SimpleNamespace(sort_by_start_time=lambda: result))
            with patch.object(speaker_backend.sherpa_onnx, 'OfflineSpeakerDiarizationConfig', return_value=config) as make_config, \
                 patch.object(speaker_backend.sherpa_onnx, 'OfflineSpeakerDiarization', return_value=detector):
                turns = speaker_backend.diarize(np.zeros(32000, dtype=np.float32), 2, directory)
                self.assertEqual(make_config.call_args.kwargs['min_duration_on'], 0.2)
                self.assertEqual(make_config.call_args.kwargs['min_duration_off'], 0.3)
                self.assertAlmostEqual(make_config.call_args.kwargs['segmentation'].pyannote.window_shift_ratio, 0.1)
                speaker_backend.diarize(np.zeros(32000, dtype=np.float32), 2, directory,
                                        min_duration_on=0.3, min_duration_off=0.5,
                                        window_shift_ratio=0.05)
                self.assertEqual(make_config.call_args.kwargs['min_duration_on'], 0.3)
                self.assertEqual(make_config.call_args.kwargs['min_duration_off'], 0.5)
                self.assertAlmostEqual(make_config.call_args.kwargs['segmentation'].pyannote.window_shift_ratio, 0.05)
            self.assertEqual(turns, [(0.0, 1.0, 'Person 1'), (1.0, 2.0, 'Person 2')])

    def test_invalid_durations_fail_before_model_download(self):
        with patch.object(speaker_backend, 'ensure_models') as ensure:
            for value in (-0.1, float('nan'), float('inf')):
                for parameter in ('min_duration_on', 'min_duration_off'):
                    with self.subTest(value=value, parameter=parameter), self.assertRaises(ValueError):
                        speaker_backend.diarize(np.zeros(16000), 2, **{parameter: value})
            for value in (0, -0.1, 1.1, float('nan')):
                with self.subTest(value=value, parameter='window_shift_ratio'), self.assertRaises(ValueError):
                    speaker_backend.diarize(np.zeros(16000), 2, window_shift_ratio=value)
            ensure.assert_not_called()


if __name__ == '__main__':
    unittest.main()
