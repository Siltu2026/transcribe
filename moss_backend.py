"""MOSS-only speaker turn extraction for the existing two-ASR pipeline."""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
MOSS_BINARY = ROOT / "models" / "moss" / "moss-transcribe"
MOSS_MODEL = ROOT / "models" / "moss" / "moss-transcribe-q5_k.gguf"


def diarize(audio, audio_path, count=None):
    """Return MOSS turns in the tuple format used by dual_asr.label_chunk."""
    if not MOSS_BINARY.is_file() or not MOSS_MODEL.is_file():
        raise FileNotFoundError("MOSS runtime or model is missing under models/moss")
    samples = np.asarray(audio, dtype=np.float32)
    duration = len(samples) / 16000
    threads = os.environ.get("MTD_THREADS", "auto")
    print(f"MOSS: labeling {duration:.1f}s of audio (threads: {threads})", flush=True)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="moss-diarization-") as directory:
        wav_path = Path(directory) / "input.wav"
        sf.write(wav_path, samples, 16000, subtype="PCM_16")
        completed = subprocess.run(
            [str(MOSS_BINARY), "transcribe", str(MOSS_MODEL), str(wav_path), "--format", "json"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
    print(f"MOSS: finished in {time.monotonic() - started:.1f}s", flush=True)
    if completed.returncode:
        details = completed.stderr.strip() or "MOSS did not write an error message to stderr"
        raise RuntimeError(f"MOSS failed ({completed.returncode}): {details}")
    try:
        segments = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"MOSS returned invalid JSON: {error}") from error
    names = {}
    turns = []
    for segment in segments:
        start, end = float(segment.get("start", 0)), float(segment.get("end", 0))
        speaker = str(segment.get("speaker", "S01"))
        if end <= start:
            continue
        names.setdefault(speaker, f"Person {len(names) + 1}")
        turns.append((start, end, names[speaker]))
    return turns
