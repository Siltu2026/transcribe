"""Download a direct audio URL and run the existing transcription workflow."""

import argparse
import re
import sys
import subprocess
import tempfile
from pathlib import Path

from web_app import _download_audio_url


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Direct HTTP(S) URL to an audio file")
    parser.add_argument("--output-dir", default="output", help="Directory for transcript and reports")
    parser.add_argument("--language", default="bn")
    parser.add_argument("--speakers", type=int, default=0,
                        help="Speaker count; 0 detects the count automatically")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="transcribe-url-", dir=str(output_dir)) as temporary:
        temporary_path = Path(temporary)
        try:
            audio_path, original_name, size = _download_audio_url(args.url, temporary_path)
            # Keep a stable, safe basename while preserving the downloaded extension.
            stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(original_name).stem).strip("._") or "recording"
            input_path = temporary_path / f"{stem}{audio_path.suffix.lower()}"
            if audio_path != input_path:
                audio_path.rename(input_path)
            print(f"Downloaded {original_name} ({size / (1024 * 1024):.1f} MB)", flush=True)
            command = [sys.executable, str(Path(__file__).with_name("transcribe.py")),
                       str(input_path), "--language", args.language, "--speakers",
                       str(args.speakers), "--output-dir", str(output_dir)]
            completed = subprocess.run(command, cwd=Path(__file__).parent)
            if completed.returncode:
                return completed.returncode
        except Exception as error:
            print(f"URL transcription failed: {type(error).__name__}: {error}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
