"""Transcribe Bengali, English, or Hindi audio with optional speaker labels."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import ctranslate2
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio

LANGUAGES = {"bn", "en", "hi"}
BENGALI_MODEL = "kayees/whisper-medium-bn-en-cs-faster"
LEGACY_BENGALI_MODEL = "OmiKhan/bangla-asr-whisper-medium-ct2"
SAMPLE_RATE = 16000


def load_model(name):
    device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    try:
        cpu_threads = int(os.environ.get("WHISPER_CPU_THREADS", "4"))
    except ValueError as error:
        raise ValueError("WHISPER_CPU_THREADS must be a positive integer") from error
    if cpu_threads < 1:
        raise ValueError("WHISPER_CPU_THREADS must be a positive integer")
    if device == "cpu":
        print(f"Whisper CPU threads: {cpu_threads}", flush=True)
    return WhisperModel(name, device=device, compute_type=compute_type, cpu_threads=cpu_threads)


def find_speakers(audio, count, audio_path=None, diarizer="moss"):
    if diarizer == "moss":
        from moss_backend import diarize
        return diarize(audio, audio_path, count)
    from speaker_backend import diarize
    return diarize(audio, count)


def speaker_at(time, turns):
    if not turns:
        return None
    active = [turn for turn in turns if turn[0] <= time < turn[1]]
    if active:
        return min(active, key=lambda turn: turn[1] - turn[0])[2]
    # ASR word midpoints often land a fraction late at a turn boundary. If a
    # word falls in the short gap immediately before a new turn, keep it with
    # the preceding speaker; this avoids moving the last word of a sentence
    # (for example, an English keyword) onto the reply that follows it.
    ordered = sorted(turns, key=lambda turn: turn[0])
    for previous, following in zip(ordered, ordered[1:]):
        if previous[1] <= time < following[0] and time - previous[1] <= 0.75:
            return previous[2]
    nearest = min(turns, key=lambda turn: min(abs(time - turn[0]), abs(time - turn[1])))
    # Word timestamps can drift slightly outside a diarizer turn, especially
    # around short replies and end-of-call audio. Keep those words attached to
    # the nearest detected voice instead of emitting an unusable Unknown label.
    # A larger gap still remains Unknown when the diarizer omitted a real turn.
    return nearest[2] if min(abs(time - nearest[0]), abs(time - nearest[1])) <= 1.5 else "Unknown"


def transcribe_audio(audio_path, language=None, model_size="small", vad=True,
                     beam_size=5, speakers=None, terms_file=None,
                     bengali_model=BENGALI_MODEL, chunk_seconds=10,
                     correction_model_path=None, output_dir=None, diarizer="moss"):
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise ValueError(f"Audio file not found: {audio_path}")
    if language is not None and language not in LANGUAGES:
        raise ValueError("Language must be bn, en, or hi")
    if beam_size < 1:
        raise ValueError("Beam size must be at least 1")
    if chunk_seconds < 1:
        raise ValueError("Chunk duration must be at least 1 second")
    if speakers is not None and speakers < 0:
        raise ValueError("Speaker count must be zero (automatic) or a positive number")

    terms = None
    if terms_file:
        terms = Path(terms_file).read_text(encoding="utf-8").strip()
        if not terms:
            raise ValueError("The terms file is empty")

    audio = decode_audio(str(audio_path))
    turns = find_speakers(audio, speakers, audio_path, diarizer) if speakers is not None else []
    multilingual_model = None
    if language != "bn":
        print(f"Loading multilingual Whisper model: {model_size}", flush=True)
        multilingual_model = load_model(model_size)
    if language is None:
        print("Detecting language...", flush=True)
        language, probability, _ = multilingual_model.detect_language(
            audio=audio, vad_filter=vad,
            vad_parameters={"min_silence_duration_ms": 500} if vad else None,
        )
        print(f"Detected language: {language} ({probability:.2f})", flush=True)
        if language not in LANGUAGES:
            raise ValueError(f"Detected unsupported language '{language}'. Choose --language bn, en, or hi.")
        if language == "bn":
            del multilingual_model
            multilingual_model = None
            import gc
            gc.collect()

    if language == "bn":
        print(f"Loading Bengali Whisper model: {bengali_model}", flush=True)
        model = load_model(bengali_model)
    else:
        model = multilingual_model

    context_seconds = 1.5
    print(f"Transcribing: {audio_path.name} ({language}, {len(audio) / SAMPLE_RATE:.1f}s)", flush=True)

    output_dir = Path(output_dir) if output_dir else audio_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / (audio_path.stem + ("_final.txt" if language == "bn" else ".txt"))
    model_output_file = output_dir / (audio_path.stem + "_model_output.txt")
    subtitle_file = output_dir / (audio_path.stem + "_final.srt")
    quality_file = output_dir / (audio_path.stem + "_quality.json")
    temporary_file = output_file.with_name(output_file.name + ".tmp")
    count = 0
    subtitle_entries = []
    raw_lines = []
    try:
        with temporary_file.open("w", encoding="utf-8") as output:
            for start in range(0, len(audio), chunk_seconds * SAMPLE_RATE):
                end = min(start + chunk_seconds * SAMPLE_RATE, len(audio))
                context_start = max(0, int(start - context_seconds * SAMPLE_RATE))
                context_end = min(len(audio), int(end + context_seconds * SAMPLE_RATE))
                offset = context_start / SAMPLE_RATE
                print(f"Processing {start / SAMPLE_RATE:.0f}-{end / SAMPLE_RATE:.0f}s...", flush=True)
                segments, _ = model.transcribe(
                    audio[context_start:context_end],
                    language=language, task="transcribe", beam_size=beam_size,
                    temperature=(0.0, 0.2, 0.4, 0.6),
                    vad_filter=vad,
                    vad_parameters={"min_silence_duration_ms": 500} if vad else None,
                    condition_on_previous_text=False,
                    max_new_tokens=384,
                    repetition_penalty=1.1,
                    no_repeat_ngram_size=4,
                    word_timestamps=True,
                    hotwords=terms,
                    # The code-switch checkpoint's custom BPE encodes the
                    # default " -" suppression as token 220 (space).
                    suppress_tokens=[] if language == "bn" and bengali_model == BENGALI_MODEL else None,
                )
                selected = []
                for segment in segments:
                    for word in segment.words or []:
                        midpoint = offset + (word.start + word.end) / 2
                        if start / SAMPLE_RATE <= midpoint < end / SAMPLE_RATE:
                            selected.append((midpoint, word.word))

                groups = []
                for midpoint, word in selected:
                    person = speaker_at(midpoint, turns)
                    if not groups or groups[-1][1] != person:
                        groups.append((midpoint, person, []))
                    groups[-1][2].append(word)
                for timestamp, person, words in groups:
                    spoken = "".join(words).strip()
                    if not spoken or (spoken.replace("০", "0").strip("0।. ,") == "" and len(spoken) <= 12):
                        continue
                    seconds = int(timestamp)
                    label = f"{person}: " if person else ""
                    line = f"[{seconds // 60:02d}:{seconds % 60:02d}] {label}{spoken}"
                    raw_lines.append(f"[{seconds // 60:02d}:{seconds % 60:02d}] {spoken}")
                    print(line, flush=True)
                    output.write(line + "\n")
                    output.flush()
                    count += 1
                    subtitle_entries.append({"start": midpoint, "text": f"{person}: {spoken}" if person else spoken})
        temporary_file.replace(output_file)
    finally:
        temporary_file.unlink(missing_ok=True)

    if language == "bn":
        model_output_file.write_text("\n".join(raw_lines) + ("\n" if raw_lines else ""), encoding="utf-8")
        blocks = []
        for index, entry in enumerate(subtitle_entries, 1):
            end = subtitle_entries[index]["start"] if index < len(subtitle_entries) else len(audio) / SAMPLE_RATE
            def srt_time(seconds):
                milliseconds = round(max(0, seconds) * 1000)
                hours, milliseconds = divmod(milliseconds, 3_600_000)
                minutes, milliseconds = divmod(milliseconds, 60_000)
                seconds_, milliseconds = divmod(milliseconds, 1000)
                return f"{hours:02d}:{minutes:02d}:{seconds_:02d},{milliseconds:03d}"
            blocks.append(f"{index}\n{srt_time(entry['start'])} --> {srt_time(end)}\n{entry['text']}\n")
        subtitle_file.write_text("\n".join(blocks).rstrip() + ("\n" if blocks else ""), encoding="utf-8")
        quality_file.write_text(json.dumps({
            "status": "complete", "verified": False, "model": bengali_model,
            "language": language, "duration_seconds": len(audio) / SAMPLE_RATE,
            "speaker_status": "complete" if speakers is not None else "not_requested",
            "outputs": {"model_output": str(model_output_file), "final": str(output_file),
                        "srt": str(subtitle_file), "quality": str(quality_file)},
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    if correction_model_path:
        import gc
        if "segments" in locals():
            del segments
        if "segment" in locals():
            del segment
        del model
        if multilingual_model is not None:
            del multilingual_model
        gc.collect()

    from keyword_analysis import analyze_file, analyze_transcript_pair
    correction_outputs = {}
    if correction_model_path:
        from transcript_correction import correct_file, write_srt_from_decisions
        raw_file = output_dir / (audio_path.stem + "_raw.txt")
        corrected_file = output_dir / (audio_path.stem + "_corrected.txt")
        correction_file = output_dir / (audio_path.stem + "_correction.json")
        raw_subtitle = output_dir / (audio_path.stem + "_raw.srt")
        raw_file.write_text(output_file.read_text(encoding="utf-8"), encoding="utf-8")
        if subtitle_file.exists():
            raw_subtitle.write_text(subtitle_file.read_text(encoding="utf-8"), encoding="utf-8")
        report, _, _ = correct_file(raw_file, correction_model_path,
                                    output_path=corrected_file, report_path=correction_file)
        output_file.write_text(corrected_file.read_text(encoding="utf-8"), encoding="utf-8")
        if raw_subtitle.exists():
            write_srt_from_decisions(raw_subtitle, report["segments"], subtitle_file)
        _, keyword_json, keyword_csv = analyze_transcript_pair(
            raw_file, corrected_file, correction_file)
        correction_outputs = {"raw": str(raw_file), "corrected": str(corrected_file),
                              "correction": str(correction_file), "keyword_json": str(keyword_json),
                              "keyword_csv": str(keyword_csv)}
    else:
        _, keyword_json, keyword_csv = analyze_file(output_file)
    keyword_summary = keyword_json.with_name(
        keyword_json.name.replace("_keyword_report.json", "_keyword_summary.txt"))
    print(f"Keyword summary saved to {keyword_summary}", flush=True)
    print(keyword_summary.read_text(encoding="utf-8"), end="", flush=True)
    if quality_file.exists():
        quality = json.loads(quality_file.read_text(encoding="utf-8"))
        quality["outputs"].update({"keyword_json": str(keyword_json), "keyword_csv": str(keyword_csv),
                                   "keyword_summary": str(keyword_summary)})
        if correction_outputs:
            quality["outputs"].update(correction_outputs)
            quality["correction_status"] = report["status"]
            quality["correction_model"] = "Qwen/Qwen3-4B GGUF"
            quality["verified"] = False
            quality["word_timestamps_status"] = "unavailable_after_text_correction"
            quality["timestamp_note"] = "Original SRT segment boundaries are preserved; corrected word-level timings are not inferred."
        quality_file.write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")

    if language == "hi":
        latin_file = audio_path.with_name(audio_path.stem + "_latin.txt")
        script = "Bengali" if language == "bn" else "Devanagari"
        try:
            result = subprocess.run(
                ["uconv", "-x", f"{script}-Latin; Latin-ASCII"],
                input=output_file.read_text(encoding="utf-8"),
                text=True, capture_output=True, check=True,
            )
        except FileNotFoundError as error:
            raise RuntimeError("Latin output requires ICU uconv (install the ICU tools package)") from error
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Latin transliteration failed: {error.stderr}") from error
        latin_file.write_text(result.stdout, encoding="utf-8")
        print(f"Latin-letter output saved to {latin_file}")

    print(f"Transcription completed: {count} lines saved to {output_file}")
    if count == 0:
        print("Warning: No speech was detected in the audio.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", help="Path to an audio file")
    parser.add_argument("--language", choices=sorted(LANGUAGES), help="Spoken language; detected if omitted")
    parser.add_argument("--model", default="small", choices=["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"], help="Multilingual model (default: small)")
    parser.add_argument("--bengali-model", default=BENGALI_MODEL, help="Bengali CTranslate2 model path or Hugging Face ID")
    parser.add_argument("--terms-file", help="UTF-8 file of names and domain terms to bias recognition")
    parser.add_argument("--speakers", type=int, metavar="N", help="Label speakers; use 0 to detect their count automatically")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--chunk-seconds", type=int, default=10, help="Audio chunk duration in seconds")
    parser.add_argument("--output-dir", default="output", help="Directory for generated transcript and report files")
    parser.add_argument("--correct-text", action="store_true", help="Run optional local Qwen3-4B correction after ASR")
    parser.add_argument("--correction-model-path", default="models/correction/qwen3-4b-q4_k_m.gguf",
                        help="Path to a local Qwen3-4B GGUF used with --correct-text")
    parser.add_argument("--no-vad", action="store_true", help="Disable voice activity detection")
    parser.add_argument("--two-model", action="store_true", help="Compatibility alias: run Hima and Kayees sequentially, then merge their ASR candidates")
    parser.add_argument("--single-model", action="store_true", help="Use only the Kayees Bengali-English Whisper model")
    parser.add_argument("--rerun-correction", action="store_true", help="Use saved _model_a.txt and _model_b.txt; skip both ASR models")
    parser.add_argument("--correction-model", choices=["mt5", "mbart", "none"], default=None,
                        help="Optional candidate-bound Bengali text corrector for a combined run")
    parser.add_argument("--hima-model-path", default="models/asr/hima-asr-onnx",
                        help="Local Hima-ASR ONNX model directory (downloaded automatically if missing)")
    parser.add_argument("--diarizer", choices=["moss", "sherpa"], default="moss",
                        help="Speaker backend for Bengali transcription (default: moss)")
    parser.add_argument("--model-b", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.single_model and args.two_model:
            raise ValueError("Choose either --single-model or --two-model, not both")
        if args.correct_text and (args.two_model or args.rerun_correction):
            raise ValueError("--correct-text applies to the primary ASR path; use transcript_correction.py for saved transcripts")
        use_combined = args.two_model or (
            args.language == "bn" and not args.single_model and not args.correct_text
        )
        if use_combined or args.rerun_correction:
            if args.language not in (None, "bn"):
                raise ValueError("Combined Hima and Kayees ASR supports Bengali only")
            if args.rerun_correction:
                from dual_asr import rerun_correction
                rerun_correction(args.audio, args.correction_model or "mt5", args.speakers,
                                 output_dir=args.output_dir)
            else:
                from dual_asr import run_pipeline
                run_pipeline(args.audio, args.bengali_model, args.model_b or args.hima_model_path,
                             args.beam_size, not args.no_vad, args.speakers,
                             args.correction_model or "none", output_dir=args.output_dir,
                             diarizer=args.diarizer)
        else:
            transcribe_audio(args.audio, args.language, args.model, not args.no_vad,
                             args.beam_size, args.speakers, args.terms_file,
                             args.bengali_model, args.chunk_seconds,
                             correction_model_path=args.correction_model_path if args.correct_text else None,
                             output_dir=args.output_dir, diarizer=args.diarizer)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"Transcription failed: {error}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nTranscription cancelled", file=sys.stderr)
        sys.exit(130)
