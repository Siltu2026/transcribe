"""CPU speaker diarization using sherpa-onnx without torch or torchaudio."""

import shutil
import tarfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import sherpa_onnx

SEGMENTATION_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
EMBEDDING_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
)
MODEL_DIR = Path(__file__).resolve().parent / "models" / "speaker_diarization"


def download(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".download")
    try:
        with urlopen(url, timeout=30) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def ensure_models(directory=MODEL_DIR):
    directory = Path(directory)
    segmentation = directory / "segmentation.onnx"
    embedding = directory / "embedding.onnx"
    if not segmentation.is_file():
        print("Downloading public speaker segmentation model...", flush=True)
        archive = directory / "segmentation.tar.bz2"
        download(SEGMENTATION_URL, archive)
        try:
            with tarfile.open(archive, "r:bz2") as tar:
                member = next((m for m in tar if m.isfile() and Path(m.name).name == "model.onnx"), None)
                if member is None:
                    raise RuntimeError("Speaker segmentation archive has no model.onnx")
                source = tar.extractfile(member)
                if source is None:
                    raise RuntimeError("Could not read speaker segmentation model")
                temporary = segmentation.with_suffix(".onnx.download")
                with source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output)
                temporary.replace(segmentation)
        finally:
            archive.unlink(missing_ok=True)
            segmentation.with_suffix(".onnx.download").unlink(missing_ok=True)
    if not embedding.is_file():
        print("Downloading public speaker embedding model...", flush=True)
        download(EMBEDDING_URL, embedding)
    return segmentation, embedding


def diarize(audio, count, directory=MODEL_DIR, *, min_duration_on=0.2,
            min_duration_off=0.3, window_shift_ratio=0.1):
    """Label speakers, retaining responses of at least 200 ms by default.

    Duration controls are in seconds. Use 0.3/0.5 to reproduce the previous
    filtering and gap merging settings.
    """
    if not np.isfinite(min_duration_on) or min_duration_on < 0:
        raise ValueError("min_duration_on must be finite and nonnegative")
    if not np.isfinite(min_duration_off) or min_duration_off < 0:
        raise ValueError("min_duration_off must be finite and nonnegative")
    if not np.isfinite(window_shift_ratio) or not 0 < window_shift_ratio <= 1:
        raise ValueError("window_shift_ratio must be finite and in (0, 1]")
    segmentation, embedding = ensure_models(directory)
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(segmentation), window_shift_ratio=window_shift_ratio,
            ),
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(embedding)),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=count if count else -1, threshold=0.5,
        ),
        min_duration_on=min_duration_on,
        min_duration_off=min_duration_off,
    )
    if not config.validate():
        raise RuntimeError("Speaker model files could not be loaded")
    detector = sherpa_onnx.OfflineSpeakerDiarization(config)
    try:
        if detector.sample_rate != 16000:
            raise RuntimeError(f"Speaker model requires {detector.sample_rate} Hz audio")
        result = detector.process(np.asarray(audio, dtype=np.float32)).sort_by_start_time()
        raw = [(float(turn.start), float(turn.end), int(turn.speaker)) for turn in result]
    finally:
        del detector
    names = {}
    for _, _, speaker in raw:
        names.setdefault(speaker, f"Person {len(names) + 1}")
    print(f"Detected {len(names)} speakers", flush=True)
    return [(start, end, names[speaker]) for start, end, speaker in raw]
