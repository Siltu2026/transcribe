"""Local web UI for Bengali-English audio transcription and keyword matching."""

import argparse
import json
import re
import shutil
import subprocess
import sys
import threading
import uuid
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / "web"
JOBS_ROOT = ROOT / "output" / "web_jobs"
KEYWORD_CONFIG = ROOT / "keyword_config.json"
MAX_UPLOAD_BYTES = 512 * 1024 * 1024
ALLOWED_EXTENSIONS = {".aac", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".wav", ".webm", ".mp4"}

_jobs = {}
_jobs_lock = threading.RLock()
_transcription_lock = threading.Lock()
_active_job = None


def _duration_seconds(path):
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=15, check=True,
        )
        return max(0.0, float(result.stdout.strip()))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _download_audio_url(url, directory):
    """Download a bounded HTTP(S) audio resource into a job directory."""
    parsed = urlsplit(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError("Audio URL must be a public http:// or https:// URL")
    request = Request(url.strip(), headers={"User-Agent": "BengaliAudioTranscriber/1.0"})
    with urlopen(request, timeout=30) as response:
        final = urlsplit(response.geturl())
        if final.scheme not in {"http", "https"}:
            raise ValueError("Audio URL redirected to an unsupported protocol")
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > MAX_UPLOAD_BYTES:
            raise ValueError("Audio URL points to a file larger than the 512 MB limit")
        name = Path(unquote(final.path)).name or "audio.mp3"
        extension = Path(name).suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            content_type = (response.headers.get_content_type() or "").lower()
            extension = {"audio/mpeg": ".mp3", "audio/wav": ".wav", "audio/x-wav": ".wav",
                         "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/ogg": ".ogg",
                         "audio/webm": ".webm", "audio/flac": ".flac"}.get(content_type, ".mp3")
        audio_path = Path(directory) / f"recording{extension}"
        temporary = audio_path.with_suffix(audio_path.suffix + ".downloading")
        total = 0
        try:
            with temporary.open("wb") as stream:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    total += len(block)
                    if total > MAX_UPLOAD_BYTES:
                        raise ValueError("Audio URL points to a file larger than the 512 MB limit")
                    stream.write(block)
            temporary.replace(audio_path)
        finally:
            temporary.unlink(missing_ok=True)
    return audio_path, name, total


def _append_log(job, line):
    job["logs"].append(line)
    if len(job["logs"]) > 1500:
        del job["logs"][:250]


def _record_progress(job, line):
    match = re.search(r"Model ([AB]):\s*(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)s", line)
    duration = job.get("duration_seconds") or 0
    if not match or not duration:
        return
    phase = match.group(1)
    end = float(match.group(3))
    ratio = min(1.0, end / duration)
    estimate = 4 + ratio * 46 if phase == "B" else 50 + ratio * 45
    job["progress"] = max(job["progress"], min(96, int(estimate)))
    job["phase"] = "Hima ASR" if phase == "B" else "Kayees ASR"


def _run_transcription(job_id):
    global _active_job
    with _transcription_lock:
        with _jobs_lock:
            job = _jobs.get(job_id)
            if job is None:
                _active_job = None
                return
            job["status"] = "running"
            job["phase"] = "Starting transcription"
            _append_log(job, "Starting Bengali-English transcription.")
        try:
            audio_path = Path(job["audio_path"])
            job["duration_seconds"] = _duration_seconds(audio_path)
            command = [
                sys.executable, str(ROOT / "transcribe.py"), str(audio_path),
                "--language", "bn", "--speakers", "2",
                "--output-dir", str(job["directory"]),
            ]
            process = subprocess.Popen(
                command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
            )
            job["process"] = process
            for raw_line in process.stdout:
                line = raw_line.rstrip("\r\n")
                with _jobs_lock:
                    _append_log(job, line)
                    _record_progress(job, line)
                    if "Final transcript:" in line:
                        job["progress"] = max(job["progress"], 96)
                        job["phase"] = "Analyzing keywords"
            return_code = process.wait()
            if return_code:
                raise RuntimeError(f"Transcription exited with status {return_code}.")

            stem = audio_path.stem
            transcript_path = Path(job["directory"]) / f"{stem}_final.txt"
            report_path = Path(job["directory"]) / f"{stem}_keyword_report.json"
            if not transcript_path.is_file() or not report_path.is_file():
                raise RuntimeError("Transcription finished without its transcript or keyword report.")
            report = json.loads(report_path.read_text(encoding="utf-8"))
            with _jobs_lock:
                job["transcript"] = transcript_path.read_text(encoding="utf-8")
                job["keywords"] = [row for row in report.get("keywords", []) if row.get("count", 0)]
                job["total_matches"] = report.get("total_matches", 0)
                job["files"] = [path.name for path in Path(job["directory"]).iterdir() if path.is_file()]
                job["progress"] = 100
                job["phase"] = "Completed"
                job["status"] = "completed"
                _append_log(job, "Transcription and keyword analysis completed.")
        except Exception as error:
            with _jobs_lock:
                job = _jobs.get(job_id)
                if job is not None:
                    job["status"] = "failed"
                    job["phase"] = "Failed"
                    job["error"] = f"{type(error).__name__}: {error}"
                    _append_log(job, job["error"])
        finally:
            with _jobs_lock:
                if job_id in _jobs:
                    _jobs[job_id]["process"] = None
                if _active_job == job_id:
                    _active_job = None


def _public_job(job):
    keys = ("id", "status", "phase", "progress", "filename", "transcript",
            "keywords", "total_matches", "logs", "files", "error")
    return {key: job.get(key) for key in keys}


def _lookup_job(job_id):
    """Recover a persisted UI job after the local web server restarts."""
    job = _jobs.get(job_id)
    if job is not None:
        return job
    directory = (JOBS_ROOT / job_id).resolve()
    if directory.parent != JOBS_ROOT.resolve() or not directory.is_dir():
        return None
    audio_paths = list(directory.glob("recording.*"))
    if len(audio_paths) != 1:
        return None
    transcript_paths = list(directory.glob("*_final.txt"))
    report_paths = list(directory.glob("*_keyword_report.json"))
    if transcript_paths and report_paths:
        try:
            report = json.loads(report_paths[0].read_text(encoding="utf-8"))
            job = {
                "id": job_id, "directory": str(directory), "audio_path": str(audio_paths[0]),
                "status": "completed", "phase": "Completed", "progress": 100,
                "filename": audio_paths[0].name,
                "transcript": transcript_paths[0].read_text(encoding="utf-8"),
                "keywords": [row for row in report.get("keywords", []) if row.get("count", 0)],
                "total_matches": report.get("total_matches", 0), "logs": [],
                "files": [path.name for path in directory.iterdir() if path.is_file()],
                "error": None, "duration_seconds": None, "process": None,
            }
        except (OSError, ValueError):
            return None
    else:
        job = {
            "id": job_id, "directory": str(directory), "audio_path": str(audio_paths[0]),
            "status": "uploaded", "phase": "Ready to transcribe", "progress": 0,
            "filename": audio_paths[0].name, "transcript": None, "keywords": [],
            "total_matches": 0, "logs": [], "files": [], "error": None,
            "duration_seconds": None, "process": None,
        }
    _jobs[job_id] = job
    return job


def _read_keyword_config():
    data = json.loads(KEYWORD_CONFIG.read_text(encoding="utf-8"))
    rows = data.get("keywords") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise ValueError("keyword_config.json must contain a keywords list")
    return rows


def _validate_keyword_config(payload):
    rows = payload.get("keywords") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or len(rows) > 500:
        raise ValueError("Send a keywords list with no more than 500 entries")
    cleaned = []
    canonical_seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each keyword must be an object")
        name = row.get("keyword")
        aliases = row.get("aliases", [])
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 120:
            raise ValueError("Each keyword needs a name between 1 and 120 characters")
        if not isinstance(aliases, list) or len(aliases) > 30:
            raise ValueError(f"Aliases for {name!r} must be a list of at most 30 entries")
        name = name.strip()
        folded = name.casefold()
        if folded in canonical_seen:
            raise ValueError(f"Duplicate keyword: {name}")
        canonical_seen.add(folded)
        alias_seen = {folded}
        alias_list = []
        for alias in aliases:
            if not isinstance(alias, str) or len(alias.strip()) > 120:
                raise ValueError(f"Aliases for {name!r} must be strings up to 120 characters")
            alias = alias.strip()
            if alias and alias.casefold() not in alias_seen:
                alias_seen.add(alias.casefold())
                alias_list.append(alias)
        cleaned.append({"keyword": name, "aliases": alias_list})
    return {"keywords": cleaned}


class Handler(BaseHTTPRequestHandler):
    server_version = "LocalTranscriptionUI/1.0"

    def log_message(self, fmt, *args):
        print(f"[{self.log_date_time_string()}] {fmt % args}", flush=True)

    def _send(self, status, body, content_type="application/json; charset=utf-8"):
        encoded = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def _json(self, status, payload):
        self._send(status, json.dumps(payload, ensure_ascii=False))

    def _body_json(self, limit=1024 * 1024):
        length = int(self.headers.get("Content-Length", "0"))
        if length < 1 or length > limit:
            raise ValueError("Invalid request size")
        data = json.loads(self.rfile.read(length))
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        return data

    def _job_id(self, path):
        match = re.fullmatch(r"/api/jobs/([0-9a-f]{32})(?:/(upload|upload-url|transcribe))?", path)
        return match.groups() if match else (None, None)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            try:
                self._send(200, (WEB_ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
            except OSError as error:
                self._json(500, {"error": str(error)})
            return
        if path == "/api/keywords":
            try:
                self._json(200, {"keywords": _read_keyword_config()})
            except Exception as error:
                self._json(500, {"error": str(error)})
            return
        job_id, action = self._job_id(path)
        if job_id and action is None:
            with _jobs_lock:
                job = _lookup_job(job_id)
                if job is None:
                    self._json(404, {"error": "Recording not found"})
                else:
                    self._json(200, _public_job(job))
            return
        self._json(404, {"error": "Not found"})

    def do_POST(self):
        global _active_job
        path = urlsplit(self.path).path
        if path == "/api/jobs":
            job_id = uuid.uuid4().hex
            directory = JOBS_ROOT / job_id
            directory.mkdir(parents=True, exist_ok=False)
            with _jobs_lock:
                _jobs[job_id] = {
                    "id": job_id, "directory": str(directory), "audio_path": None,
                    "status": "created", "phase": "Waiting for audio", "progress": 0,
                    "filename": None, "transcript": None, "keywords": [],
                    "total_matches": 0, "logs": [], "files": [], "error": None,
                    "duration_seconds": None, "process": None,
                }
            self._json(201, {"id": job_id})
            return
        if path == "/api/keywords":
            try:
                with _jobs_lock:
                    if _active_job is not None:
                        self._json(409, {"error": "Wait until transcription finishes before changing keywords"})
                        return
                    config = _validate_keyword_config(self._body_json())
                    temporary = KEYWORD_CONFIG.with_name(KEYWORD_CONFIG.name + ".tmp")
                    temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
                    temporary.replace(KEYWORD_CONFIG)
                self._json(200, config)
            except Exception as error:
                self._json(400, {"error": str(error)})
            return

        job_id, action = self._job_id(path)
        if not job_id:
            self._json(404, {"error": "Not found"})
            return
        with _jobs_lock:
            job = _lookup_job(job_id)
        if job is None:
            self._json(404, {"error": "Recording not found"})
            return
        if action == "upload":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > MAX_UPLOAD_BYTES:
                    raise ValueError("Audio file must be between 1 byte and 512 MB")
                original_name = Path(unquote(self.headers.get("X-Filename", "audio.m4a"))).name
                extension = Path(original_name).suffix.lower()
                if extension not in ALLOWED_EXTENSIONS:
                    raise ValueError("Use an audio file such as WAV, MP3, M4A, FLAC, OGG, or WEBM")
                with _jobs_lock:
                    if job["status"] != "created":
                        raise ValueError("Audio was already uploaded for this recording")
                audio_path = Path(job["directory"]) / f"recording{extension}"
                temporary = audio_path.with_suffix(audio_path.suffix + ".uploading")
                remaining = length
                with temporary.open("wb") as stream:
                    while remaining:
                        block = self.rfile.read(min(1024 * 1024, remaining))
                        if not block:
                            raise ValueError("Upload ended before the full file was received")
                        stream.write(block)
                        remaining -= len(block)
                temporary.replace(audio_path)
                with _jobs_lock:
                    job.update({"audio_path": str(audio_path), "filename": original_name,
                                "status": "uploaded", "phase": "Ready to transcribe"})
                    _append_log(job, f"Uploaded {original_name} ({length / (1024 * 1024):.1f} MB).")
                self._json(200, {"id": job_id, "filename": original_name})
            except Exception as error:
                self._json(400, {"error": str(error)})
            return
        if action == "upload-url":
            try:
                payload = self._body_json(limit=16 * 1024)
                url = payload.get("url")
                if not isinstance(url, str) or not url.strip():
                    raise ValueError("Provide an audio URL")
                with _jobs_lock:
                    if job["status"] != "created":
                        raise ValueError("Audio was already uploaded for this recording")
                audio_path, original_name, length = _download_audio_url(url, job["directory"])
                with _jobs_lock:
                    job.update({"audio_path": str(audio_path), "filename": original_name,
                                "status": "uploaded", "phase": "Ready to transcribe"})
                    _append_log(job, f"Downloaded {original_name} ({length / (1024 * 1024):.1f} MB).")
                self._json(200, {"id": job_id, "filename": original_name})
            except Exception as error:
                self._json(400, {"error": f"Could not download audio URL: {error}"})
            return
        if action == "transcribe":
            with _jobs_lock:
                if job["status"] != "uploaded":
                    self._json(409, {"error": "Upload an audio file first"})
                    return
                if _active_job is not None:
                    self._json(409, {"error": "Another recording is being transcribed. Please wait."})
                    return
                _active_job = job_id
                job["status"] = "queued"
                job["phase"] = "Queued"
            threading.Thread(target=_run_transcription, args=(job_id,), daemon=True).start()
            self._json(202, {"id": job_id, "status": "queued"})
            return
        self._json(404, {"error": "Not found"})

    def do_DELETE(self):
        path = urlsplit(self.path).path
        job_id, action = self._job_id(path)
        if not job_id or action is not None:
            self._json(404, {"error": "Not found"})
            return
        with _jobs_lock:
            job = _lookup_job(job_id)
            if job is None:
                self._json(404, {"error": "Recording not found"})
                return
            if job["status"] in {"queued", "running"}:
                self._json(409, {"error": "Wait for transcription to finish before clearing this recording"})
                return
            directory = Path(job["directory"]).resolve()
            if directory.parent != JOBS_ROOT.resolve() or directory.name != job_id:
                self._json(400, {"error": "Invalid recording directory"})
                return
            shutil.rmtree(directory, ignore_errors=False)
            del _jobs[job_id]
        self._json(200, {"cleared": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: local machine only)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Audio transcription UI: http://{args.host}:{args.port}", flush=True)
    print("Press Ctrl+C to stop the local server.", flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nStopping transcription UI.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
