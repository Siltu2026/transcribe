# Audio transcription project handoff

Updated: 2026-12-17. This note records the user's goals, the current code, measured results, and known problems. Check the live files before changing behavior.

## Goal and output style

- Transcribe recordings in West Bengal / Kolkata Bengali, including natural spoken wording and English code mixing. English words should appear in English letters, while Bengali words remain in Bengali script.
- Produce speaker labels and timestamps like the user-supplied sample in `test_audio_reference.srt`.
- Keep the workflow automatic for new recordings. The user does not want a manual selection step between ASR outputs.
- CPU and memory are limited. Load speech models sequentially and release one before loading the next.
- Never claim that a text-only language model verified what was spoken. Do not invent words to make speech grammatical.

## Code map

- `transcribe.py`: default combined Bengali ASR, with explicit Kayees-only, English, and Hindi paths.
- `dual_asr.py`: sequential Hima and Kayees inference on aligned 10-second chunks, keyword-aware candidate selection, timestamps, comparison, optional speaker labels, and correction-only rerun from saved transcripts.
- `web_app.py` and `web/index.html`: local browser UI for uploads, live logs, keyword editing, final results, and per-recording cleanup under `output/web_jobs/`.
- `context_correction.py`: optional mT5/mBART candidate-bound context correction. Its suggestions can select wording already present in A or B; they do not add new words.
- `speaker_backend.py`: CPU speaker diarization through sherpa-onnx. `benchmark_correction.py`: WER/CER against a verified reference. Tests are in `tests/`.

## Models and dependencies

- Default Bengali models: Hima-ASR ONNX CPU int8 and Kayees `kayees/whisper-medium-bn-en-cs-faster` through Faster-Whisper/CTranslate2 int8. They load sequentially. Hima is the base transcript; Kayees is the alternate audio-grounded candidate. On differing spans, Kayees is selected if it matches more configured keywords; the merge never inserts wording that neither recognizer produced.
- Kayees requires `suppress_tokens=[]`. Use `--single-model` for Kayees alone. Hima files are stored in ignored `models/asr/hima-asr-onnx/` and downloaded automatically when missing.
- Candidate-bound text corrector: optional `manavdhamecha77/GEC-mT5-Small-Bangla` or `asif00/mbart_bn_error_correction`; correction is off by default for combined ASR. The mT5 checkpoint needs its SentencePiece tokenizer. Transformers emits a tied-weights warning, but forcing `tie_word_embeddings=False` broke weight loading in the installed version; `context_correction.py` checks the expected ties instead.
- Earlier single-model measurements are retained in `output/benchmarks/asr_benchmark_report.json`; combined measurements are in `output/test_audio_combined_benchmark.json`.
- Install dependencies with `.venv/bin/python -m pip install -r requirements-correction.txt`. The local virtual environment uses Python 3.14. Model downloads require network access and disk space.
- Optional post-ASR correction is implemented in `transcript_correction.py` and disabled by default. `--correct-text` uses a local Qwen3-4B Q4_K_M GGUF through `llama-cpp-python`; it retains raw and corrected files, strict JSON correction details, and dual raw/corrected keyword reports. The correction code only accepts literal substitutions that pass JSON, source-span, and token-expansion checks; a text model has not heard the audio. Context terms are editable in `context_terms.json` and are not forced replacements.
- Qwen and Gemma 3 4B Instruct Q4_K_M were run sequentially against the verified 17-segment sample. Qwen changed 3 segments, had 1 rejected segment, reduced WER 55.12% to 54.63%, and raised CER 33.45% to 33.54%; keyword recall did not change. Gemma left all 17 segments unchanged. Full measurements are in `test_audio_correction_model_comparison.json`. Correction takes around 2–3 minutes on the 4-core CPU and causes swap pressure; leave it off by default.

## Commands

```bash
# New recording: Hima + Kayees, local inference, outputs in output/
.venv/bin/python transcribe.py call.m4a --language bn --speakers 2 --output-dir output

# Optional Kayees-only run
.venv/bin/python transcribe.py call.m4a --language bn --single-model --output-dir output

# Local browser frontend
.venv/bin/python web_app.py

# Reuse call_model_a.txt and call_model_b.txt; no ASR run.
.venv/bin/python transcribe.py call.m4a --language bn --rerun-correction --speakers 2

# Reuse the saved ASR outputs with the conservative mT5 stage instead.
.venv/bin/python transcribe.py call.m4a --language bn --rerun-correction --correction-model mt5 --speakers 2

# Tests
.venv/bin/python -m unittest discover -s tests -q

# Optional local post-ASR correction
.venv/bin/python transcribe.py call.m4a --language bn --correct-text \
  --correction-model-path models/correction/qwen3-4b/Qwen3-4B-Q4_K_M.gguf

# Correct a saved raw transcript without ASR
.venv/bin/python transcript_correction.py call_raw.txt \
  --model models/correction/qwen3-4b/Qwen3-4B-Q4_K_M.gguf
```

The primary path writes `call_model_output.txt`, `call_final.txt`, `call_final.srt`, and `call_quality.json`.

## Verified sample and measured accuracy

- Audio: `test_audio.m4a` (about 79.8 seconds).
- `test_audio_reference.srt` and `test_audio_reference.txt` are the user's verified wording. `test_audio_verified.srt` and `test_audio_verified.txt` are output copies of that reference; these are **not automatically generated**.
- The verified sample has 24 speaker turns, Bengali and English mixed in the style the user wants. It can be used to benchmark changes, but it is only one recording.
- On the verified sample with aligned 10-second chunks, Hima alone scored 31.71% WER / 21.62% CER and 41.7% keyword recall; Kayees alone scored 55.12% / 33.45% and 100% keyword recall. The combined result scored 33.66% / 22.42%, with 100% keyword precision and recall. It trades about 2 WER points against Hima alone for full configured-keyword recall. Full measurements are in `output/test_audio_combined_benchmark.json`.
- The direct Qwen merge was removed because it repeated unrelated chunks. Correction-only runs now use the candidate-bound mT5 path.
- The user specifically expects terms such as `Advanced Data Analytics with Gen AI`, `SDF Building`, `IndusNet`, `course`, `office`, and `4th floor` in English letters where spoken. The reference is evidence for this sample, not a transcript to copy into future calls.

## Important limitations and next work

1. The combined workflow has been benchmarked on only one verified call. Check proper nouns, omitted speech, speaker turns, and English terms on more recordings.
2. Prefer audio-grounded recognition or rescoring for uncertain words. A text-only correction model cannot recover or verify speech that both ASR models miss. Avoid using Qwen3-0.6B as a trusted final transcriber.
3. The current ASR saves 10-second chunks; correction-only runs do not preserve precise original word timestamps. SRT timing and speaker turns from that route are approximate. The verified SRT has precise user-provided timings.
4. Fixed English-term replacement was removed at the user's request. English words need to come from an audio recognizer, and raw A and B transcripts remain unchanged for comparison.
5. A `complete` status means the code ran, not that the transcript is accurate. The quality report's confidence labels are rules, not calibrated probabilities.
6. The frontend binds to localhost by default. Clear removes only the selected recording job's folder, not model files or the shared keyword dictionary.

## Git and generated files

The `main` branch and `origin/main` matched at commit `ecbf1a1` when this note was written. `.gitignore` excludes `.venv/`, `models/`, and local agent directories. Large model files were removed from the pushed commit history. Keep future model weights and downloaded caches out of Git. Sample recordings, verified transcripts, and generated outputs are now removed from the Git index and ignored; local reference files are preserved. This does not remove artifacts from existing Git history.

## Local artifact cleanup

Unused Bengali base/small checkpoints, the evaluated Gemma checkpoint, the converted `test_audio.wav`, and the stale root quality report were removed. Hima, speaker models, and the optional Qwen model remain. Historical benchmark reports are under `output/benchmarks/`; latest results remain under `output/`. Verified reference audio and transcripts remain on disk. Recordings, private transcripts, generated reports, caches, and model binaries are excluded from Git; source code and keyword/context configuration remain eligible for tracking.
