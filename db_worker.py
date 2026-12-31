"""Cron worker for transcribing pending message-board call recordings."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pymysql

from keyword_analysis import analyze_segments
from web_app import _download_audio_url

ROOT = Path(__file__).resolve().parent
_WORKER_LOCK_FILE = None
PENDING_SQL = (
    "SELECT * FROM message_boards "
    "WHERE phone_call_recording_url IS NOT NULL "
    "AND audio_keywords_total_count IS NULL and audio_transcript_process_status IS NULL ORDER BY id LIMIT 20"
)


def _acquire_worker_lock():
    """Allow only one Linux worker, including its transcription child, at a time."""
    if os.name != "posix":
        return None
    import fcntl

    lock_path = ROOT / ".cache" / "db_worker.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = lock_path.open("a+")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_file.close()
        return None
    return lock_file


def _load_dotenv():
    """Load simple KEY=value entries without requiring another dependency."""
    path = ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_dotenv()


def _env(name, default=None):
    return os.environ.get(name, default)


def connect():
    return pymysql.connect(
        host=_env("DB_HOST", "127.0.0.1"),
        port=int(_env("DB_PORT", "3306")),
        user=_env("DB_USER", "db"),
        password=_env("DB_PASSWORD", "db"),
        database=_env("DB_NAME", "kicrm_live"),
        charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor,
        autocommit=False,
    )


def load_keywords(connection):
    with connection.cursor() as cursor:
        cursor.execute("SELECT var_val FROM settings WHERE setting_var=%s", ("phone_call_keywords",))
        row = cursor.fetchone()
    if not row or not row.get("var_val"):
        return []
    return [{"keyword": value.strip(), "aliases": []}
            for value in row["var_val"].split(",") if value.strip()]


def _find_final(directory, stem):
    path = directory / f"{stem}_final.txt"
    if path.is_file():
        return path
    raise RuntimeError(f"Transcription did not produce {path.name}")


def process_row(row, keywords, speakers=2, diarizer="moss"):
    recording_url = row["phone_call_recording_url"]
    # Keep all downloaded audio and ASR-generated files outside the project.
    # TemporaryDirectory removes them on success, failure, or interruption.
    with tempfile.TemporaryDirectory(prefix=f"message-board-{row['id']}-") as folder:
        folder = Path(folder)
        audio_path, original_name, _ = _download_audio_url(recording_url, folder)
        stem = Path(original_name).stem or f"message_board_{row['id']}"
        safe_stem = "".join(char if char.isalnum() or char in "._-" else "_" for char in stem).strip("._")
        safe_stem = safe_stem or f"message_board_{row['id']}"
        input_path = folder / f"{safe_stem}{audio_path.suffix.lower()}"
        audio_path.rename(input_path)
        command = [sys.executable, str(ROOT / "transcribe.py"), str(input_path),
                   "--language", "bn", "--speakers", str(speakers),
                   "--diarizer", diarizer, "--output-dir", str(folder)]
        inherited_fds = (_WORKER_LOCK_FILE.fileno(),) if _WORKER_LOCK_FILE else ()
        completed = subprocess.run(command, cwd=ROOT, check=False, pass_fds=inherited_fds)
        if completed.returncode:
            raise RuntimeError(f"transcribe.py exited with status {completed.returncode}")
        transcript_path = _find_final(folder, safe_stem)
        transcript_text = transcript_path.read_text(encoding="utf-8").strip()
        # Analyze the final transcript using only the database keyword list.
        from keyword_analysis import read_transcript
        report = analyze_segments(read_transcript(transcript_path), keywords)
        matched = [item for item in report["keywords"] if item["count"]]
        keyword_summary = json.dumps(
            {item["keyword"]: item["count"] for item in matched},
            ensure_ascii=False,
        )
        return transcript_text, keyword_summary, report["total_matches"]


def process_pending(limit=20, speakers=2, diarizer="moss"):
    connection = connect()
    processed = 0
    try:
        keywords = load_keywords(connection)
        if not keywords:
            raise RuntimeError("No phone_call_keywords value found in settings")
        with connection.cursor() as cursor:
            cursor.execute(PENDING_SQL.replace("LIMIT 20", "LIMIT %s"), (int(limit),))
            rows = cursor.fetchall()
        for row in rows:
            try:
                # Claim this row before downloading audio so another cron
                # invocation will not start the same recording concurrently.
                with connection.cursor() as cursor:
                    cursor.execute(
                        "UPDATE message_boards SET audio_transcript_process_status=2 "
                        "WHERE id=%s AND audio_keywords_total_count IS NULL "
                        "AND audio_transcript_process_status IS NULL",
                        (row["id"],),
                    )
                    claimed = cursor.rowcount == 1
                connection.commit()
                if not claimed:
                    print(f"Skipped message_boards.id={row['id']} (already claimed)", flush=True)
                    continue
                transcript, keyword_summary, total = process_row(row, keywords, speakers, diarizer)
                with connection.cursor() as cursor:
                    cursor.execute(
                        "UPDATE message_boards SET audio_transcript_text=%s, "
                        "audio_keywords_total_count=%s, audio_keywords_wise_count=%s, "
                        "audio_transcript_process_status=1 WHERE id=%s",
                        (transcript, total, keyword_summary, row["id"]),
                    )
                connection.commit()
                processed += 1
                print(f"Processed message_boards.id={row['id']} ({total} keyword matches)", flush=True)
            except Exception as error:
                connection.rollback()
                # Mark failed jobs pending again so a later cron run can retry.
                with connection.cursor() as cursor:
                    cursor.execute(
                        "UPDATE message_boards SET audio_transcript_process_status=NULL "
                        "WHERE id=%s AND audio_transcript_process_status=2",
                        (row["id"],),
                    )
                connection.commit()
                print(f"Failed message_boards.id={row['id']}: {type(error).__name__}: {error}",
                      file=sys.stderr, flush=True)
    finally:
        connection.close()
    print(f"Completed: {processed}/{len(rows)} recordings processed", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--speakers", type=int, default=2,
                        help="Expected speaker count (default: 2; use 0 for automatic detection)")
    parser.add_argument("--diarizer", choices=["moss", "sherpa"], default="moss",
                        help="Speaker backend (default: moss)")
    args = parser.parse_args()
    if args.speakers < 0:
        parser.error("--speakers cannot be negative")
    _WORKER_LOCK_FILE = _acquire_worker_lock()
    if os.name == "posix" and _WORKER_LOCK_FILE is None:
        print("Another db_worker is already running; exiting.", flush=True)
        raise SystemExit(0)
    try:
        raise SystemExit(process_pending(max(1, min(args.limit, 20)), args.speakers, args.diarizer))
    finally:
        if _WORKER_LOCK_FILE:
            _WORKER_LOCK_FILE.close()
