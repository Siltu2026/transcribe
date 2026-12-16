"""Sequential Bengali ASR and conservative automatic transcript reconciliation."""

import gc
import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from faster_whisper.audio import decode_audio

from transcribe import BENGALI_MODEL, SAMPLE_RATE, find_speakers, load_model, speaker_at

MODEL_B = "parismitaglobalsolutions/indicconformer-sherpa-onnx"
CHUNK_SECONDS = 10
CONTEXT_SECONDS = 1.5


def stamp(seconds):
    seconds = int(seconds)
    return f"[{seconds // 60:02d}:{seconds % 60:02d}]"


def chunks(audio):
    for start in range(0, len(audio), CHUNK_SECONDS * SAMPLE_RATE):
        end = min(start + CHUNK_SECONDS * SAMPLE_RATE, len(audio))
        yield start, end


def run_model_a(audio, model_name=BENGALI_MODEL, beam_size=5, vad=True):
    print(f"Model A: loading {model_name}", flush=True)
    model = load_model(model_name)
    model.max_length = 880  # Recommended by this CT2 model card for Bengali tokenization.
    results = []
    try:
        for start, end in chunks(audio):
            left = max(0, int(start - CONTEXT_SECONDS * SAMPLE_RATE))
            right = min(len(audio), int(end + CONTEXT_SECONDS * SAMPLE_RATE))
            offset = left / SAMPLE_RATE
            print(f"Model A: {start / SAMPLE_RATE:.0f}-{end / SAMPLE_RATE:.0f}s", flush=True)
            segments, _ = model.transcribe(
                audio[left:right], language="bn", task="transcribe",
                beam_size=beam_size, temperature=(0.0, 0.2, 0.4, 0.6),
                vad_filter=vad,
                vad_parameters={"min_silence_duration_ms": 500} if vad else None,
                condition_on_previous_text=False, max_new_tokens=384,
                repetition_penalty=1.1, no_repeat_ngram_size=4,
                word_timestamps=True,
            )
            words = []
            timed_words = []
            logprobs = []
            for segment in segments:
                for word in segment.words or []:
                    midpoint = offset + (word.start + word.end) / 2
                    if start / SAMPLE_RATE <= midpoint < end / SAMPLE_RATE:
                        words.append(word.word)
                        timed_words.append({"time": midpoint, "text": word.word.strip()})
                        logprobs.append(segment.avg_logprob)
            text = "".join(words).strip()
            results.append({"start": start / SAMPLE_RATE, "end": end / SAMPLE_RATE,
                            "text": text, "words": timed_words,
                            "avg_logprob": sum(logprobs) / len(logprobs) if logprobs else None})
    finally:
        del model
        gc.collect()
    return results


def run_model_b(audio, repo=MODEL_B):
    """Run the public AI4Bharat Bengali IndicConformer int8 ONNX export."""
    try:
        import sherpa_onnx
    except ImportError as error:
        raise RuntimeError(
            "Model B requires sherpa-onnx. Install requirements-two-model.txt."
        ) from error
    from huggingface_hub import hf_hub_download

    local = Path(repo)
    if local.is_dir():
        model_path = local / "bn" / "model.int8.onnx"
        tokens_path = local / "tokens.txt"
        if not model_path.is_file() or not tokens_path.is_file():
            raise FileNotFoundError(f"Model B directory needs bn/model.int8.onnx and tokens.txt: {local}")
    else:
        print(f"Model B: downloading public Bengali ONNX files from {repo}", flush=True)
        model_path = Path(hf_hub_download(repo, filename="bn/model.int8.onnx"))
        tokens_path = Path(hf_hub_download(repo, filename="tokens.txt"))

    print(f"Model B: loading {model_path}", flush=True)
    recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(model_path), tokens=str(tokens_path),
        num_threads=2, decoding_method="greedy_search",
    )
    results = []
    try:
        for start, end in chunks(audio):
            print(f"Model B: {start / SAMPLE_RATE:.0f}-{end / SAMPLE_RATE:.0f}s", flush=True)
            stream = recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, np.asarray(audio[start:end], dtype=np.float32))
            recognizer.decode_stream(stream)
            results.append({"start": start / SAMPLE_RATE, "end": end / SAMPLE_RATE,
                            "text": stream.result.text.strip(), "score": None})
            del stream
    finally:
        del recognizer
        gc.collect()
    return results


def tokens(text):
    return re.findall(r"\S+", text)


def normalized(token):
    token = unicodedata.normalize("NFKC", token).casefold()
    return "".join(ch for ch in token if ch.isalnum() or unicodedata.category(ch).startswith("M"))


def quality_penalty(words):
    if not words:
        return 4
    keys = [normalized(word) for word in words if normalized(word)]
    if not keys:
        return 4
    penalty = 0
    for i in range(2, len(keys)):
        if keys[i] == keys[i - 1] == keys[i - 2]:
            penalty += 2
    if len(keys) <= 2 and all(key.isdigit() for key in keys):
        penalty += 3
    if any("�" in word for word in words):
        penalty += 2
    return penalty


def choose_difference(a_words, b_words, a_chunk, left_agreement, right_agreement):
    a_penalty = quality_penalty(a_words)
    b_penalty = quality_penalty(b_words)
    if not a_words and b_words:
        return "B", "Model A omitted this span", "low"
    if not b_words and a_words:
        return "A", "Model B omitted this span", "low"
    if a_penalty > b_penalty:
        return "B", "Model A has repetition or malformed text", "low"
    if b_penalty > a_penalty:
        return "A", "Model B has repetition or malformed text", "low"
    # Model A's log probability is used only as an internal warning. It is
    # never compared numerically with Model B's differently defined score.
    if a_chunk.get("avg_logprob") is not None and a_chunk["avg_logprob"] < -1.2:
        return "B", "Model A's own decoding probability is low", "low"
    context = "matching words on both sides" if left_agreement and right_agreement else "limited matching context"
    return "A", f"Ambiguous; retained Model A with {context}", "low"


def reconcile_chunk(a_chunk, b_chunk):
    a_words, b_words = tokens(a_chunk["text"]), tokens(b_chunk["text"])
    a_keys = [normalized(word) for word in a_words]
    b_keys = [normalized(word) for word in b_words]
    matcher = SequenceMatcher(None, a_keys, b_keys, autojunk=False)
    opcodes = matcher.get_opcodes()
    output = []
    details = []
    for index, (tag, a1, a2, b1, b2) in enumerate(opcodes):
        left_match = index > 0 and opcodes[index - 1][0] == "equal"
        right_match = index + 1 < len(opcodes) and opcodes[index + 1][0] == "equal"
        a_span, b_span = a_words[a1:a2], b_words[b1:b2]
        if tag == "equal":
            chosen, reason, confidence = "both", "normalized words agree", "high"
            selected = a_span
        else:
            chosen, reason, confidence = choose_difference(a_span, b_span, a_chunk, left_match, right_match)
            selected = a_span if chosen == "A" else b_span
        output.extend(selected)
        details.append({"kind": tag, "model_a": " ".join(a_span), "model_b": " ".join(b_span),
                        "chosen": chosen, "confidence": confidence, "reason": reason})
    return " ".join(output).strip(), details


def label_chunk(final_chunk, a_chunk, turns):
    """Map merged words to Model A's timestamps, then to diarized turns."""
    final_words = tokens(final_chunk["text"])
    a_words = a_chunk.get("words") or []
    if not final_words:
        return []
    if len(a_words) != len(tokens(a_chunk["text"])):
        a_words = [{"time": a_chunk["start"] + (i + 0.5) *
                    (a_chunk["end"] - a_chunk["start"]) / max(1, len(tokens(a_chunk["text"]))),
                    "text": word} for i, word in enumerate(tokens(a_chunk["text"]))]
    a_keys = [normalized(item["text"]) for item in a_words]
    f_keys = [normalized(word) for word in final_words]
    times = [None] * len(final_words)
    for tag, a1, a2, f1, f2 in SequenceMatcher(None, a_keys, f_keys, autojunk=False).get_opcodes():
        if tag == "equal":
            for ai, fi in zip(range(a1, a2), range(f1, f2)):
                times[fi] = a_words[ai]["time"]
        elif f2 > f1:
            left = a_words[a1 - 1]["time"] if a1 else a_chunk["start"]
            right = a_words[a2]["time"] if a2 < len(a_words) else a_chunk["end"]
            for i, fi in enumerate(range(f1, f2), 1):
                times[fi] = left + (right - left) * i / (f2 - f1 + 1)
    groups = []
    for time, word in zip(times, final_words):
        person = speaker_at(time, turns)
        if not groups or groups[-1]["person"] != person:
            groups.append({"start": time, "person": person, "words": []})
        groups[-1]["words"].append(word)
    return [{"start": item["start"], "text": f"{item['person']}: {' '.join(item['words'])}"}
            for item in groups]


def write_lines(path, chunks_):
    path.write_text("".join(f"{stamp(chunk['start'])} {chunk['text']}\n" for chunk in chunks_), encoding="utf-8")


def subtitle_time(seconds):
    millis = round(max(0, seconds) * 1000)
    hours, millis = divmod(millis, 3600000)
    minutes, millis = divmod(millis, 60000)
    whole, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole:02d},{millis:03d}"


def write_srt(path, entries):
    blocks = []
    for index, entry in enumerate(entries, 1):
        blocks.append(f"{index}\n{subtitle_time(entry['start'])} --> "
                      f"{subtitle_time(entry['end'])}\n{entry['text']}\n")
    path.write_text("\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")


def read_lines(path):
    """Read the timestamped transcript format written by write_lines."""
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        match = re.fullmatch(r"\[(\d+):(\d\d)\]\s*(.*)", line)
        if not match:
            raise ValueError(f"Invalid transcript line {number} in {path}")
        rows.append({"start": int(match[1]) * 60 + int(match[2]), "text": match[3],
                     "avg_logprob": None})
    for i, row in enumerate(rows):
        row["end"] = rows[i + 1]["start"] if i + 1 < len(rows) else row["start"] + CHUNK_SECONDS
    return rows


def run_pipeline(audio_path, model_a=BENGALI_MODEL, model_b=MODEL_B, beam_size=5, vad=True, speakers=None, correction_model="mt5"):
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise ValueError(f"Audio file not found: {audio_path}")
    audio = decode_audio(str(audio_path))
    prefix = audio_path.with_suffix("")
    paths = {name: prefix.with_name(prefix.name + suffix) for name, suffix in {
        "model_a": "_model_a.txt", "model_b": "_model_b.txt",
        "comparison": "_comparison.json", "correction": "_context_correction.json",
        "final": "_final.txt", "quality": "_quality.json",
    }.items()}
    a_chunks = run_model_a(audio, model_a, beam_size, vad)
    write_lines(paths["model_a"], a_chunks)
    gc.collect()

    b_error = None
    try:
        b_chunks = run_model_b(audio, model_b)
    except Exception as error:
        b_error = f"{type(error).__name__}: {error}"
        b_chunks = []
        print(f"Model B unavailable: {b_error}", flush=True)
    write_lines(paths["model_b"], b_chunks)
    gc.collect()

    return finish_pipeline(audio, audio_path, a_chunks, b_chunks, model_a, model_b,
                           b_error, speakers, correction_model)


def rerun_correction(audio_path, correction_model="llm", speakers=None, text_model=None):
    """Rebuild final outputs from saved ASR transcripts without loading ASR models."""
    audio_path = Path(audio_path)
    prefix = audio_path.with_suffix("")
    a_path = prefix.with_name(prefix.name + "_model_a.txt")
    b_path = prefix.with_name(prefix.name + "_model_b.txt")
    if not a_path.is_file() or not b_path.is_file():
        raise ValueError(f"Saved ASR transcripts required: {a_path} and {b_path}")
    a_chunks, b_chunks = read_lines(a_path), read_lines(b_path)
    if not a_chunks or not b_chunks or len(a_chunks) != len(b_chunks):
        raise ValueError("Both saved transcripts must have the same nonzero number of chunks")
    if any(a["start"] != b["start"] for a, b in zip(a_chunks, b_chunks)):
        raise ValueError("Saved ASR transcript timestamps do not match")
    if speakers is not None and not audio_path.is_file():
        raise ValueError(f"Audio file required for speaker labels: {audio_path}")
    audio = decode_audio(str(audio_path)) if speakers is not None else None
    if correction_model == "llm":
        from text_merge import MODEL, merge_transcripts
        final_chunks, details = merge_transcripts(a_chunks, b_chunks, text_model or MODEL)
        output = prefix.with_name(prefix.name + "_final.txt")
        subtitle = prefix.with_name(prefix.name + "_final.srt")
        report = prefix.with_name(prefix.name + "_context_correction.json")
        quality_path = prefix.with_name(prefix.name + "_quality.json")
        speaker_error = None
        if speakers is not None:
            try:
                turns = find_speakers(audio, speakers)
                if not turns:
                    raise RuntimeError("Speaker detector found no voice turns")
                labeled = [line for final_chunk, a_chunk in zip(final_chunks, a_chunks)
                           for line in label_chunk(final_chunk, a_chunk, turns)]
                write_lines(output, labeled)
                for i, line in enumerate(labeled):
                    line["end"] = (labeled[i + 1]["start"] if i + 1 < len(labeled)
                                   else final_chunks[-1]["end"])
                write_srt(subtitle, labeled)
            except Exception as error:
                speaker_error = f"{type(error).__name__}: {error}"
                write_lines(output, final_chunks)
                write_srt(subtitle, final_chunks)
        else:
            write_lines(output, final_chunks)
            write_srt(subtitle, final_chunks)
        report.write_text(json.dumps({"status": "complete", "model": text_model or MODEL,
                                      "method": "direct_text_merge", "segments": details,
                                      "rejected_segments": sum(bool(d.get("rejection_reason")) for d in details)},
                                     ensure_ascii=False, indent=2), encoding="utf-8")
        quality = {"correction_status": "complete", "correction_model": text_model or MODEL,
                   "merge_status": "text_model", "speaker_error": speaker_error,
                   "rejected_model_segments": sum(bool(d.get("rejection_reason")) for d in details),
                   "confidence_note": "Text-only model cannot verify spoken words; output is unverified against audio.",
                   "outputs": {"final": str(output), "srt": str(subtitle), "correction": str(report),
                               "model_a": str(a_path), "model_b": str(b_path)}}
        quality_path.write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Final transcript: {output}", flush=True)
        print(f"Quality report: {quality_path}", flush=True)
        return quality
    return finish_pipeline(audio, audio_path, a_chunks, b_chunks, BENGALI_MODEL,
                           MODEL_B, None, speakers, correction_model)


def finish_pipeline(audio, audio_path, a_chunks, b_chunks, model_a, model_b,
                    b_error, speakers, correction_model):
    prefix = Path(audio_path).with_suffix("")
    paths = {name: prefix.with_name(prefix.name + suffix) for name, suffix in {
        "model_a": "_model_a.txt", "model_b": "_model_b.txt",
        "comparison": "_comparison.json", "correction": "_context_correction.json",
        "final": "_final.txt", "quality": "_quality.json",
    }.items()}

    final_chunks = []
    comparisons = []
    for i, a_chunk in enumerate(a_chunks):
        b_chunk = b_chunks[i] if i < len(b_chunks) else None
        if b_chunk is None:
            merged = a_chunk["text"]
            spans = [{"kind": "model_b_missing", "model_a": merged, "model_b": "",
                      "chosen": "A", "confidence": "low", "reason": "Model B unavailable"}]
        else:
            merged, spans = reconcile_chunk(a_chunk, b_chunk)
        final_chunks.append({"start": a_chunk["start"], "end": a_chunk["end"], "text": merged})
        comparisons.append({"start": a_chunk["start"], "end": a_chunk["end"],
                            "model_a": a_chunk["text"], "model_b": b_chunk["text"] if b_chunk else "",
                            "model_a_avg_logprob": a_chunk["avg_logprob"],
                            "model_b_score": b_chunk.get("score") if b_chunk else None,
                            "spans": spans})
    correction_result = {"status": "disabled", "model": None, "changed_spans": 0}
    if correction_model != "none":
        try:
            from context_correction import apply_context_correction, text_from_spans
            comparisons, correction_result = apply_context_correction(
                comparisons, a_chunks, b_chunks, correction_model)
            final_chunks = [{"start": item["start"], "end": item["end"],
                             "text": text_from_spans(item["spans"])} for item in comparisons]
        except Exception as error:
            correction_result = {"status": "unavailable", "model": correction_model,
                                 "changed_spans": 0,
                                 "error": f"{type(error).__name__}: {error}"}
            print(f"Context correction unavailable: {correction_result['error']}", flush=True)
    paths["correction"].write_text(json.dumps(correction_result, ensure_ascii=False, indent=2), encoding="utf-8")

    from english_terms import format_english_words
    for chunk in final_chunks:
        chunk["text"] = format_english_words(chunk["text"])

    speaker_error = None
    if speakers is not None:
        try:
            turns = find_speakers(audio, speakers)
            if not turns:
                raise RuntimeError("Speaker detector found no voice turns")
            labeled = [line for final_chunk, a_chunk in zip(final_chunks, a_chunks)
                       for line in label_chunk(final_chunk, a_chunk, turns)]
            write_lines(paths["final"], labeled)
        except Exception as error:
            speaker_error = f"{type(error).__name__}: {error}"
            print(f"Speaker labels unavailable: {speaker_error}", flush=True)
            write_lines(paths["final"], final_chunks)
    else:
        write_lines(paths["final"], final_chunks)
    paths["comparison"].write_text(json.dumps(comparisons, ensure_ascii=False, indent=2), encoding="utf-8")
    total = sum(len(item["spans"]) for item in comparisons)
    high = sum(span["confidence"] == "high" for item in comparisons for span in item["spans"])
    quality = {"model_a": model_a, "model_b": model_b,
               "model_a_status": "complete", "model_b_status": "complete" if not b_error else "unavailable",
               "model_b_error": b_error,
               "speaker_status": "complete" if speakers is not None and not speaker_error else ("unavailable" if speakers is not None else "not_requested"),
               "speaker_error": speaker_error,
               "correction_status": correction_result["status"],
               "correction_model": correction_result.get("model"),
               "correction_changed_spans": correction_result.get("changed_spans", 0),
               "merge_status": "two_model" if not b_error else "model_a_fallback",
               "agreement_spans": high, "low_confidence_spans": total - high,
               "total_spans": total,
               "confidence_note": "Confidence labels are relative rules, not calibrated probabilities. Model scores are never compared across architectures.",
               "outputs": {key: str(path) for key, path in paths.items()}}
    paths["quality"].write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Final transcript: {paths['final']}", flush=True)
    print(f"Quality report: {paths['quality']}", flush=True)
    return quality
