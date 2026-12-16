# Audio transcription

Install the base environment with `python -m pip install -r requirements.txt`.

```bash
.venv/bin/python transcribe.py test_audio.m4a --language bn
```

This writes `test_audio.txt` and, for Bengali and Hindi, a `_latin.txt` transliteration. English is written directly to the text file. Bengali uses `OmiKhan/bangla-asr-whisper-medium-ct2`; English and Hindi use the multilingual Whisper model. The script transcribes overlapping 10-second windows and keeps each word once by timestamp.

## Speaker labels

Speaker labeling uses the same `sherpa-onnx` CPU runtime as Model B. Install the optional dependency set:

```bash
.venv/bin/python -m pip install -r requirements-speakers.txt
.venv/bin/python transcribe.py test_audio.m4a --language bn --speakers 2
```

`--speakers 2` uses a known two-person count. `--speakers 0` estimates the count. Lines are labeled `Person 1`, `Person 2`, in first-appearance order. These are voice clusters, not identities. The speaker models are downloaded from public sherpa-onnx GitHub releases on first use and stored under `models/speaker_diarization/`. No account is needed. The output cannot reliably separate overlapping voices; inspect labels on phone calls.

## Names and terminology

`--terms-file terms.txt` passes UTF-8 terms to Whisper as hotwords, one or more terms per line. This can help recurring names or course titles, but can also worsen recognition. Compare a sample with and without it before using it in production.

`--bengali-model PATH_OR_HF_ID` accepts another CTranslate2 Whisper model. A model trained on your own Kolkata call recordings is the best path to reliable accent adaptation; this project does not include one. Keep a small, manually corrected sample set to compare candidate models before changing the default.

## Two-model Bengali pipeline

The existing single-model command remains available. For sequential Model A + Model B processing:

```bash
.venv/bin/python -m pip install -r requirements-two-model.txt
.venv/bin/python transcribe.py test_audio.m4a --language bn --two-model
```

Model B now uses the public [Bengali IndicConformer int8 ONNX export](https://huggingface.co/parismitaglobalsolutions/indicconformer-sherpa-onnx). It needs no account or token. The script downloads only `bn/model.int8.onnx` and the shared `tokens.txt` on first use, then runs the repository's documented `sherpa-onnx` CPU API. You can pass a local directory containing those two files with `--model-b PATH` to run offline. The ONNX export is a community conversion of AI4Bharat's Bengali IndicConformer CTC model. Its accuracy on this specific Kolkata recording has not been measured here.

For voice labels in the automatically merged transcript, install `requirements-speakers.txt` and add `--speakers 2` (or `--speakers 0` to estimate the count):

```bash
.venv/bin/python -m pip install -r requirements-speakers.txt
.venv/bin/python transcribe.py test_audio.m4a --language bn --two-model --speakers 2
```

The pipeline runs the models sequentially, freeing Model A before loading Model B. Speaker detection runs after both ASR passes. It writes:

- `test_audio_model_a.txt`: complete Model A transcript
- `test_audio_model_b.txt`: complete Model B transcript when available
- `test_audio_comparison.json`: aligned agreement and disagreement spans, choices, reasons, and model-specific scores
- `test_audio_context_correction.json`: correction-model suggestions, contexts, and candidate-bound choices
- `test_audio_final.txt`: automatically merged Bengali transcript
- `test_audio_quality.json`: run status and quality summary

The final transcript is always generated automatically after Model A completes. If Model B cannot load, the final file uses Model A and the quality report marks all spans low confidence. If speaker detection cannot load, the final transcript remains available without labels and the quality report records the speaker error. This is a degraded run, not a verified two-model result. The merge does not compare scores across model architectures. It favors agreement; disagreements with an obvious omission, repeated words, or malformed text are resolved by those rules. Ambiguous differences default to Model A and are marked low confidence. Neither model is specifically validated on Kolkata phone calls here.

## Context correction and benchmarking

If both ASR transcript files already exist, rerun only the Bengali correction and merge stage:

```bash
.venv/bin/python transcribe.py test_audio.m4a --language bn --rerun-correction
.venv/bin/python transcribe.py test_audio.m4a --language bn --rerun-correction --speakers 2
```

This reads `test_audio_model_a.txt` and `test_audio_model_b.txt`, sends both versions of each timed segment with neighboring context to the open [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) instruction model, and writes its direct correction to `test_audio_final.txt` and `test_audio_final.srt`. The SRT file has timestamps and, with `--speakers 2`, speaker labels. The prompt asks the model to keep Bengali words in Bengali script and spoken English terms in English letters. The model downloads on first use; no login is required. Neither ASR model is loaded. Use `--text-model` to select another compatible local or Hugging Face instruction model. The output is not audio-verified, so check uncertain names and words before relying on it.

Final Bengali transcripts also convert a small set of recognizable spoken English terms (such as `course`, `office`, and `Data Analytics`) to English letters. This formatting cannot identify every English word from phonetic Bengali ASR text; it does not repair missing or misheard words. The saved Model A and Model B files keep their original text for comparison.

The two-model command now runs a third stage using the smaller `manavdhamecha77/GEC-mT5-Small-Bangla` model by default. Install its optional dependencies first:

```bash
.venv/bin/python -m pip install -r requirements-correction.txt
.venv/bin/python transcribe.py test_audio.m4a --language bn --two-model --speakers 2
```

Use `--correction-model mbart` to try `asif00/mbart_bn_error_correction`, or `--correction-model none` to disable the third stage. Only one correction model loads after both ASR models have been released. The project currently uses the ungated Bengali IndicConformer as Model B; it no longer uses gated SraVaani.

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
