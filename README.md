# Audio transcription

Install the base environment with `python -m pip install -r requirements.txt`.

```bash
.venv/bin/python transcribe.py call.m4a --language bn --output-dir output
```

Generated transcripts and reports go to `output/` by default; `--output-dir` can point elsewhere.

For Bengali (`--language bn`), the default runs Hima-ASR and Kayees Whisper sequentially on the same 10-second chunks. Hima supplies the starting transcript; Kayees supplies a second audio-grounded candidate to the deterministic merger. When a differing Kayees span matches more configured keywords than Hima's candidate, the merger selects Kayees' span; it never inserts text that neither model produced. Hima's CPU int8 model is downloaded automatically to `models/asr/hima-asr-onnx` on first use; later runs can work offline. Its model card lists Apache-2.0 and Gemma-terms components, so review the upstream license before commercial deployment. Kayees (`kayees/whisper-medium-bn-en-cs-faster`) is an int8 CTranslate2 Whisper model trained for Bengali-English code-switching. It requires `suppress_tokens=[]`: its custom tokenizer makes the default suppression ban a space token and collapse English word boundaries. Use `--single-model` to run Kayees alone. Bengali runs write both model transcripts, a comparison report, `_final.txt`, `_final.srt`, and `_quality.json` under `output/`.

## Keyword frequency reports

Every transcript run also analyzes its final transcript and writes `_keyword_summary.txt`, `_keyword_report.json`, and `_keyword_report.csv`. The text summary lists only matched configured keywords and their counts; correction runs show `raw -> corrected` counts. The same summary is printed after transcription. Edit `keyword_config.json` to add, change, or remove canonical keywords and explicit aliases. Bengali spellings count only if listed as aliases. Matching is case-insensitive, respects complete word boundaries, and does not expand plurals unless configured as aliases. The current aliases include spellings seen in the verified sample; they improve that sample's keyword precision/recall, but do not correct the transcript itself.

Analyze an existing TXT or SRT without loading audio or an ASR model:

```bash
.venv/bin/python keyword_analysis.py test_audio_final.txt
```

Use `--config path/to/keywords.json` to select another dictionary. Reports include zero-count keywords, speaker counts when labels exist, match timestamps, and `keywords_not_found`.

## Local web frontend

Start the browser interface from the project directory:

```bash
.venv/bin/python web_app.py
```

Open `http://127.0.0.1:8000`. The page uploads audio, runs the Hima + Kayees Bengali comparison and merge workflow with MOSS speaker turns, streams progress and logs, then shows the final transcript and matched keywords. Use **View keywords** to add, edit, remove, or configure aliases; changes save to `keyword_config.json`. Each recording and its generated outputs are isolated in `output/web_jobs/`. **Clear recording and outputs** deletes only that job's audio and generated files from the server. The frontend uses Python's standard library and adds no web framework dependency. The server binds to localhost by default.

## Optional local transcript correction

Correction is off by default. It runs after ASR only when `--correct-text` is supplied. The selected first candidate is Qwen3-4B in GGUF format through the optional `llama-cpp-python` runtime. Qwen3-4B is Apache-2.0 licensed; the official Q4_K_M file is approximately 2.5 GB. At 4-bit, allow roughly 3.2–4 GB for weights, context cache, and runtime. The current 4-core, 7.6 GiB system can only run this after ASR has released its model and may still face memory pressure. On the verified 17-segment sample, one full correction request took about 2 minutes 45 seconds on CPU. CPU inference is slow. The model is text-only and is never treated as having heard the audio.

Install the optional runtime and download one model only:

```bash
.venv/bin/python -m pip install -r requirements-correction-llama.txt
.venv/bin/hf download Qwen/Qwen3-4B-GGUF Qwen3-4B-Q4_K_M.gguf --local-dir models/correction/qwen3-4b
.venv/bin/python transcribe.py call.m4a --language bn --correct-text --correction-model-path models/correction/qwen3-4b/Qwen3-4B-Q4_K_M.gguf
```

The JSON correction report preserves segment IDs, original/corrected text, literal substitutions, reason and uncertainty. Corrections that fail parsing/validation preserve raw wording. Confirmed edits must be exact, non-expanding substitutions supported by text; script changes need an explicit context-term alias. Uncertain suggestions stay outside confirmed keyword counts. `context_terms.json` supplies terminology to the correction prompt, but does not force insertions or control keyword counts. Raw/corrected keyword reports include occurrence segment IDs and exact-or-alias match type; uncertain possible matches are separate.

To correct a saved transcript without ASR, run `.venv/bin/python transcript_correction.py call_raw.txt --model models/correction/qwen3-4b/Qwen3-4B-Q4_K_M.gguf`. It creates `call_corrected.txt`, `call_correction.json`, and raw/corrected keyword reports; pass `--srt call_raw.srt` to preserve SRT intervals when rewriting subtitles. The benchmark command is `benchmark_transcripts.py --raw call_raw.txt --corrected call_corrected.txt --reference verified.txt`.

`output/benchmarks/correction_benchmark_report.json` records the current benchmark against `test_audio_reference.txt`. The primary ASR transcript scored 55.12% WER and 33.45% CER. The updated Qwen prompt proposed one unsupported spelling change and failed validation on three repeated-source cases; the stricter phonetic check rejects that proposal, leaving the final text unchanged. This did not improve WER, CER, or keyword precision/recall. Directly applying Bengali GEC mT5 to the mixed transcript damaged the output substantially, so it is not selected for the primary code-switching workflow. Correction remains optional and should be reviewed against the spoken audio.

Gemma 3 4B Instruct was also loaded sequentially as a Q4_K_M GGUF (about 2.49 GB). It completed the same 17-segment CPU sample without changing any segments, so it did not improve WER, CER, or keyword recall. The model card uses Google's Gemma Terms of Use, not Apache-2.0; review the [Gemma terms](https://ai.google.dev/gemma/terms) before use. Detailed measurements are in `test_audio_correction_model_comparison.json`.

## Speaker labels

Speaker labeling uses MOSS by default and runs as a separate stage after ASR. The Bengali workflow still runs the Hima + Kayees comparison and merge; MOSS only supplies the timestamped speaker turns. MOSS runtime/model files are stored under `models/moss/`.

After pulling the repository on a new server, install the native runtime and model with:

```bash
sudo apt update
sudo apt install -y git cmake build-essential ffmpeg
.venv/bin/python -m pip install -r requirements.txt
bash scripts/install_moss.sh
```

The installer builds the runtime in `/tmp/moss-transcribe.cpp`, copies the executable to `models/moss/`, and downloads the public Q5_K model there. These native/model files are intentionally not tracked by Git; run the installer once on each server.

The installer can use CMake from `.venv/bin/cmake`, but CMake is only the build tool. The server must also provide working C and C++ compilers (`cc`/`c++`, GCC, or Clang) in `PATH`. If you do not have sudo access and those compilers are unavailable, ask the host to enable them or build the runtime on a compatible Linux machine and copy `models/moss/moss-transcribe` to the server; installing CMake in the venv alone is not enough.

```bash
.venv/bin/python -m pip install -r requirements-speakers.txt
.venv/bin/python transcribe.py test_audio.m4a --language bn --speakers 2
```

`--speakers 2` uses a known two-person count. `--speakers 0` estimates the count. Lines are labeled `Person 1`, `Person 2`, in first-appearance order. These are voice clusters, not identities. MOSS accepts uploaded audio after conversion to 16 kHz mono WAV. The output cannot reliably separate overlapping voices; inspect labels on phone calls.

The database worker also defaults to MOSS:

```bash
.venv/bin/python db_worker.py --limit 1
```

To use the retained sherpa-onnx backend instead, select it explicitly with `--diarizer sherpa`:

```bash
.venv/bin/python transcribe.py test_audio.m4a --language bn --speakers 2 --diarizer sherpa
.venv/bin/python db_worker.py --limit 1 --diarizer sherpa
```

Sherpa models are stored under `models/speaker_diarization/`; install its optional dependencies with `requirements-speakers.txt` if they are not already installed.

## Names and terminology

`--terms-file terms.txt` passes UTF-8 terms to Whisper as hotwords, one or more terms per line. This can help recurring names or course titles, but can also worsen recognition. Compare a sample with and without it before using it in production.

`--bengali-model PATH_OR_HF_ID` accepts another CTranslate2 Whisper model. A model trained on your own Kolkata call recordings is the best path to reliable accent adaptation; this project does not include one. Keep a small, manually corrected sample set to compare candidate models before changing the default.

## Combined Bengali ASR

The standard Bengali command runs both recognizers and merges their candidates without a text-only model:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python transcribe.py call.m4a --language bn --output-dir output
```

The merge uses only words proposed by Hima or Kayees. It does not call Qwen or another text corrector. On the verified sample using aligned 10-second chunks, Hima alone scored 31.71% WER / 21.62% CER, Kayees alone scored 55.12% / 33.45%, and the combined output scored 33.66% / 22.42%. Configured-keyword precision and recall were both 100% for this sample. The merge trades about 2 WER points against Hima alone for full keyword recall; this is a one-call measurement.

To use only Kayees Whisper, add `--single-model`. `--two-model` remains accepted as an explicit compatibility alias for the combined path.

For voice labels in the automatically merged transcript, install `requirements-speakers.txt` and add `--speakers 2` (or `--speakers 0` to estimate the count):

```bash
.venv/bin/python -m pip install -r requirements-speakers.txt
.venv/bin/python transcribe.py test_audio.m4a --language bn --two-model --speakers 2
```

On CPU, Faster Whisper uses 4 threads by default. Set `WHISPER_CPU_THREADS=6` in `.env` for `db_worker.py`, or prefix a command with `WHISPER_CPU_THREADS=6`, to try another thread count for Kayees. `MTD_THREADS` controls MOSS separately. Compare timings on the same recording; more threads do not always reduce elapsed time.

The pipeline runs the models sequentially and releases each model before loading the next. Speaker detection runs after both ASR passes. It writes:

- `test_audio_model_a.txt`: Hima transcript (or Kayees if Hima is unavailable)
- `test_audio_model_b.txt`: Kayees transcript when available
- `test_audio_comparison.json`: aligned agreement and disagreement spans, choices, reasons, and model-specific scores
- `test_audio_context_correction.json`: correction-model suggestions, contexts, and candidate-bound choices
- `test_audio_final.txt`: automatically merged Bengali transcript
- `test_audio_final.srt`: merged transcript with approximate subtitle times
- `test_audio_quality.json`: run status and quality summary

The final transcript is generated automatically after both audio passes. If either model cannot load, the final file uses the available model and the quality report marks the fallback. The optional text correction stage compares candidates from both models but cannot verify speech without audio.

## Context correction and benchmarking

If both ASR transcript files already exist, rerun only the Bengali correction and merge stage:

```bash
.venv/bin/python transcribe.py test_audio.m4a --language bn --rerun-correction
.venv/bin/python transcribe.py test_audio.m4a --language bn --rerun-correction --speakers 2
```

This reads `test_audio_model_a.txt` and `test_audio_model_b.txt` and uses the same candidate-bound mT5 correction as `--two-model`. It only selects words present in an ASR transcript. Neither ASR model is loaded. The output is not audio-verified, so check uncertain names and words before relying on it.

The combined primary workflow preserves the separate raw output from both audio recognizers. The correction tools remain optional experiments on saved transcripts; text-only correction cannot verify words against audio.

An optional third stage can use the smaller `manavdhamecha77/GEC-mT5-Small-Bangla` model. It is off by default. Install its optional dependencies first:

```bash
.venv/bin/python -m pip install -r requirements-correction.txt
.venv/bin/python transcribe.py test_audio.m4a --language bn --two-model --speakers 2
```

Use `--correction-model mt5` to enable mT5, `--correction-model mbart` to try `asif00/mbart_bn_error_correction`, or `--correction-model none` to keep correction disabled. Only one correction model loads after both ASR models have been released.

The correction stage gives each model the full available sentence and its adjacent sentences from **both** ASR candidate transcripts. If ASR omits punctuation for a long stretch, it uses the full neighboring 10-second phrases and records those contexts. Inputs longer than 512 tokenizer tokens are skipped rather than truncated. Its generated text is logged to `test_audio_context_correction.json`, but only wording already present in Model A or Model B may enter the final transcript. Agreed spans stay unchanged. A correction-model choice remains low confidence because text alone cannot establish what was spoken. Speaker labels are applied after correction.

These models were trained to fix written Bengali, not to verify speech. The mT5 model card warns about code mixing, slang, and dialects; the mBART card reports weak performance on complex words and shorter sentences. For this reason, the correction stage may leave many disagreements unchanged. The quality report records if a correction model cannot load.

To measure WER and CER, provide a **manually verified** Bengali transcript of the recording in a UTF-8 file and run:

```bash
.venv/bin/python benchmark_correction.py \
  --comparison test_audio_comparison.json \
  --reference verified_test_audio.txt \
  --output correction_benchmark.json
```

The benchmark runs mT5 and mBART sequentially against the same reference and reports Model A, Model B, baseline merge, and both candidate-bound correction variants. Negative `wer_change_vs_baseline` and `cer_change_vs_baseline` mean an improvement. `test_audio_reference.txt` and `test_audio_reference.srt` contain the user-supplied verified transcript for the sample call. On this one recording, both saved ASR candidates have 52.2% WER against that reference. This is not evidence of performance on other calls. A grammatical-error-correction model's published GLEU or writing-error WER is not a speech-transcription WER.
