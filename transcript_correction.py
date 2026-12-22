"""Optional, local-only context correction for already transcribed text."""

import argparse
import json
import re
import unicodedata
from pathlib import Path

DEFAULT_TERMS = Path(__file__).with_name("context_terms.json")
SEGMENT = re.compile(r"^(\[\d{1,}:\d{2}(?::\d{2}(?:[,.]\d{1,3})?)?\]\s*(?:(?:Person \d+|SPEAKER_\d+|Unknown):\s*)?)(.*)$")
SRT_TIME = re.compile(r"^(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})$")
WORD = re.compile(r"[\w\u0980-\u09FF]+", re.UNICODE)


def _script_profile(text):
    profile = set()
    if any("\u0980" <= char <= "\u09ff" for char in text):
        profile.add("bengali")
    if re.search(r"[A-Za-z]", text):
        profile.add("latin")
    return profile


def _term_signatures(terms):
    signatures = {}
    for item in terms:
        canonical = tuple(WORD.findall(item["term"].casefold()))
        for variant in [item["term"], *item.get("aliases", [])]:
            signature = tuple(WORD.findall(variant.casefold()))
            if signature:
                signatures[signature] = canonical
    return signatures


def _edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, 1):
        current = [i]
        for j, right_char in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (left_char != right_char)))
        previous = current
    return previous[-1]


def _supported_token_pair(old, new, term_signatures):
    old_tokens = WORD.findall(unicodedata.normalize("NFKC", old).casefold())
    new_tokens = WORD.findall(unicodedata.normalize("NFKC", new).casefold())
    if len(old_tokens) != len(new_tokens):
        return term_signatures.get(tuple(old_tokens)) == tuple(new_tokens)
    if term_signatures.get(tuple(old_tokens)) == tuple(new_tokens):
        return True
    for old_token, new_token in zip(old_tokens, new_tokens):
        scale = max(len(old_token), len(new_token), 1)
        if _edit_distance(old_token, new_token) / scale > 0.45:
            return False
    return True


def load_terms(path=DEFAULT_TERMS):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    terms = data.get("terms") if isinstance(data, dict) else None
    if not isinstance(terms, list):
        raise ValueError("Context dictionary must contain a 'terms' array")
    for item in terms:
        if (not isinstance(item, dict) or not isinstance(item.get("term"), str)
                or not isinstance(item.get("aliases", []), list)
                or any(not isinstance(alias, str) for alias in item.get("aliases", []))):
            raise ValueError("Each context term needs a term string and aliases string array")
    return terms


def load_qwen(model_path, n_ctx=4096, n_threads=4):
    """Load one local GGUF; llama-cpp-python is an optional dependency."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Qwen GGUF not found: {path}")
    try:
        from llama_cpp import Llama
    except ImportError as error:
        raise RuntimeError("Install llama-cpp-python to enable local GGUF correction") from error
    return Llama(model_path=str(path), n_ctx=min(n_ctx, 3072), n_threads=n_threads,
                 n_batch=128, verbose=False)


def parse_transcript(path):
    """Parse TXT/SRT segments while preserving each original prefix and interval."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    segments = []
    if path.suffix.lower() == ".srt":
        for block in re.split(r"\n\s*\n", text.strip()) if text.strip() else []:
            lines = block.splitlines()
            time_index = next((i for i, line in enumerate(lines) if SRT_TIME.fullmatch(line.strip())), None)
            if time_index is None:
                continue
            payload = " ".join(lines[time_index + 1:]).strip()
            label = ""
            label_match = re.match(r"((?:Person \d+|SPEAKER_\d+|Unknown):\s*)(.*)$", payload)
            if label_match:
                label, payload = label_match.groups()
            time_match = SRT_TIME.fullmatch(lines[time_index].strip())
            start_time = (int(time_match[1]) * 3600 + int(time_match[2]) * 60 +
                          int(time_match[3]) + int(time_match[4]) / 1000)
            end_time = (int(time_match[5]) * 3600 + int(time_match[6]) * 60 +
                        int(time_match[7]) + int(time_match[8]) / 1000)
            segments.append({"prefix": "\n".join(lines[:time_index + 1]) + "\n" + label,
                             "text": payload, "separator": "\n\n", "format": "srt",
                             "start_timestamp": start_time, "end_timestamp": end_time,
                             "speaker": label.rstrip(": ") or None, "approximate": False})
    else:
        for line in text.splitlines(keepends=True):
            body = line.rstrip("\r\n")
            match = SEGMENT.match(body)
            if match:
                stamp = re.match(r"\[(\d+):(\d{2})(?::(\d{2})(?:[,.](\d{1,3}))?)?\]", match.group(1))
                start_time = None
                if stamp:
                    start_time = (int(stamp[1]) * 60 + int(stamp[2]) if stamp[3] is None else
                                  int(stamp[1]) * 3600 + int(stamp[2]) * 60 + int(stamp[3]) +
                                  int((stamp[4] or "0").ljust(3, "0")) / 1000)
                speaker = re.search(r"((?:Person \d+|SPEAKER_\d+|Unknown)):\s*", match.group(1))
                segments.append({"prefix": match.group(1), "text": match.group(2),
                                 "separator": "\n", "format": "txt",
                                 "start_timestamp": start_time, "end_timestamp": None,
                                 "speaker": speaker.group(1) if speaker else None, "approximate": True})
            elif body.strip():
                segments.append({"prefix": "", "text": body, "separator": "\n", "format": "txt"})
    return segments, text


def _strict_validate(raw, segment_id, original, allowed_cross_script=None):
    """Accept only a fully explained series of literal, non-expanding substitutions."""
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("segment_id") != segment_id or data.get("original") != original:
        raise ValueError("Correction JSON does not match input segment")
    if data.get("status") not in {"corrected", "unchanged", "uncertain"} or not isinstance(data.get("changes"), list):
        raise ValueError("Invalid correction status or changes")
    rebuilt = original
    for change in data["changes"]:
        if not isinstance(change, dict) or not all(isinstance(change.get(k), str) for k in ("original", "corrected", "reason")):
            raise ValueError("Invalid change object")
        if change.get("status") not in {"supported", "uncertain"}:
            raise ValueError("Invalid change status")
        old, new = change["original"], change["corrected"]
        if not old or rebuilt.count(old) != 1:
            raise ValueError("Change source must occur exactly once in original segment")
        term_signatures = allowed_cross_script or {}
        if not _supported_token_pair(old, new, term_signatures):
            raise ValueError("Correction is not a local spelling or terminology match")
        old_scripts, new_scripts = _script_profile(old), _script_profile(new)
        if old_scripts and new_scripts and old_scripts.isdisjoint(new_scripts):
            old_signature = tuple(WORD.findall(old.casefold()))
            new_signature = tuple(WORD.findall(new.casefold()))
            if not (old_signature in term_signatures and
                    term_signatures.get(old_signature) == new_signature):
                raise ValueError("Correction may not change script without an explicit terminology alias")
        if change["status"] == "uncertain":
            continue
        rebuilt = rebuilt.replace(old, new, 1)
    if data["status"] == "uncertain":
        # Preserve the input; retain only a concrete, explicitly uncertain proposal.
        if data.get("corrected", original) != original:
            data["possible_text"] = data["corrected"]
        data["corrected"] = original
    elif data.get("corrected") != rebuilt:
        raise ValueError("Corrected text is not exactly explained by validated substitutions")
    return data


def correct_segments(segments, model, terms):
    decisions = []
    batch_size = 4
    change_schema = {"type": "object", "properties": {
        "original": {"type": "string"}, "corrected": {"type": "string"},
        "reason": {"type": "string"}, "status": {"type": "string", "enum": ["supported", "uncertain"]}},
        "required": ["original", "corrected", "reason", "status"], "additionalProperties": False}
    row_schema = {"type": "object", "properties": {
        "segment_id": {"type": "integer"}, "changes": {"type": "array", "items": change_schema},
        "status": {"type": "string", "enum": ["corrected", "unchanged", "uncertain"]}},
        "required": ["segment_id", "changes", "status"],
        "additionalProperties": False}
    json_schema = {"type": "object", "properties": {
        "segments": {"type": "array", "items": row_schema}}, "required": ["segments"],
        "additionalProperties": False}
    from llama_cpp import LlamaGrammar
    grammar = LlamaGrammar.from_json_schema(json.dumps(json_schema), verbose=False)
    for start in range(0, len(segments), batch_size):
        batch = segments[start:start + batch_size]
        records = []
        for offset, segment in enumerate(batch):
            records.append({"segment_id": start + offset + 1, "original": segment["text"],
                            "speaker_context": segment.get("prefix", "")})
        prompt = ("You are a conservative copy editor for Bengali-English speech transcripts. You did not hear the audio. "
                  "Make minimal local corrections to clear Bengali or English spelling errors, phonetically clear English terms, "
                  "and obvious Bengali or English grammar errors such as a clear inflection or agreement error. "
                  "Do not improve style, formalize speech, translate, or rewrite a sentence. Preserve meaning, language script, "
                  "code-switches, repetitions, incomplete speech, speaker intent, and word order. Never add, delete, or move words. "
                  "Each supported change must replace a literal source span with the same number of lexical tokens. "
                  "A dictionary term is only a reference: use it only when the source span itself gives strong spelling or phonetic evidence; "
                  "never insert a term just because it fits the context. Mark unclear cases uncertain and leave them unchanged. "
                  "Uncertain segments must stay unchanged and use status uncertain. Return only JSON object "
                  "{\"segments\":[{\"segment_id\":1,\"changes\":[],\"status\":\"unchanged\"}]}. Each change has original, corrected, "
                  "reason, status (supported or uncertain). Use concise reasons. Top status is corrected, unchanged, "
                  "or uncertain. Treat the ordered segments as context only for resolving a local correction; do not transfer "
                  "words across segment boundaries. For no change return an empty changes array and status unchanged. "
                  "To keep the answer short, return each segment ID and only its literal changes.\n"
                  f"Segments: {json.dumps(records, ensure_ascii=False)}\n"
                  f"Reference terminology (not insertions): {json.dumps(terms, ensure_ascii=False)}\n/no_think")
        try:
            response = model.create_chat_completion(
                messages=[{"role": "user", "content": prompt}], temperature=0,
                max_tokens=1536, grammar=grammar)
            raw = response["choices"][0]["message"]["content"]
            parsed = json.loads(raw)
            returned = parsed.get("segments") if isinstance(parsed, dict) else None
            if not isinstance(returned, list):
                raise ValueError(f"Model response has no segments array; keys={list(parsed) if isinstance(parsed, dict) else type(parsed).__name__}; text={raw[:240]!r}")
            by_id = {item.get("segment_id"): item for item in returned if isinstance(item, dict)}
        except Exception as error:
            by_id = {}
            batch_error = f"{type(error).__name__}: {error}"
        for offset, segment in enumerate(batch):
            segment_id = start + offset + 1
            original = segment["text"]
            changes = []
            try:
                row = by_id.get(segment_id)
                if row is None:
                    raise ValueError(batch_error if "batch_error" in locals() else "Missing segment in model response")
                changes = row.get("changes")
                if not isinstance(changes, list):
                    raise ValueError("Model changes must be an array")
                confirmed, proposed = original, original
                for change in changes:
                    if not isinstance(change, dict):
                        raise ValueError("Invalid change object")
                    old, new = change.get("original"), change.get("corrected")
                    if not isinstance(old, str) or not isinstance(new, str) or not old:
                        raise ValueError("Invalid source or replacement text")
                    if proposed.count(old) != 1:
                        raise ValueError("Change source must occur exactly once")
                    if len(WORD.findall(new)) > len(WORD.findall(old)) + 1:
                        raise ValueError("Correction expands the source beyond a fused-word spelling fix")
                    proposed = proposed.replace(old, new, 1)
                    if change.get("status") == "supported":
                        confirmed = confirmed.replace(old, new, 1)
                state = row.get("status")
                if state not in {"corrected", "unchanged", "uncertain"}:
                    raise ValueError("Invalid correction status")
                expected_state = ("corrected" if confirmed != original else
                                  "uncertain" if proposed != original or state == "uncertain" else "unchanged")
                if state != expected_state:
                    raise ValueError("Correction status does not match its changes")
                candidate = {"segment_id": segment_id, "original": original,
                             "corrected": confirmed, "changes": changes,
                             "status": expected_state}
                decision = _strict_validate(json.dumps(candidate, ensure_ascii=False), segment_id, original,
                                            _term_signatures(terms))
                if proposed != confirmed:
                    decision["possible_text"] = proposed
            except Exception as error:
                decision = {"segment_id": segment_id, "original": original, "corrected": original,
                            "changes": [], "rejected_changes": changes,
                            "status": "validation_failed",
                            "error": f"{type(error).__name__}: {error}"}
            segment["corrected"] = decision["corrected"]
            segment["status"] = decision["status"]
            decisions.append(decision)
        if "batch_error" in locals():
            del batch_error
    return decisions


def render(segments, original, path):
    if Path(path).suffix.lower() == ".srt":
        blocks = []
        for segment in segments:
            blocks.append(f"{segment['prefix']}{segment['corrected']}")
        return "\n\n".join(blocks) + ("\n" if blocks else "")
    pieces = []
    for segment in segments:
        pieces.append(segment["prefix"] + segment["corrected"] + segment["separator"])
    result = "".join(pieces)
    return result if result.endswith("\n") or not result else result + "\n"


def write_srt_from_decisions(raw_srt, decisions, output_srt):
    segments, original = parse_transcript(raw_srt)
    if len(segments) != len(decisions):
        Path(output_srt).write_text(original, encoding="utf-8")
        return False
    for segment, decision in zip(segments, decisions):
        segment["corrected"] = decision.get("corrected", segment["text"])
    Path(output_srt).write_text(render(segments, original, raw_srt), encoding="utf-8")
    return True


def correct_file(raw_path, model_path, terms_path=DEFAULT_TERMS, output_path=None,
                 report_path=None, runtime_loader=load_qwen):
    raw_path = Path(raw_path)
    segments, original_text = parse_transcript(raw_path)
    output_path = Path(output_path) if output_path else raw_path.with_name(raw_path.stem.replace("_raw", "") + "_corrected" + raw_path.suffix)
    report_path = Path(report_path) if report_path else raw_path.with_name(raw_path.stem.replace("_raw", "") + "_correction.json")
    model_label = ("Gemma 3 4B Instruct GGUF" if "gemma" in str(model_path).casefold()
                   else "Qwen/Qwen3-4B GGUF")
    report = {"status": "unavailable", "model": model_label, "input": str(raw_path),
              "confidence_note": "Model status is a review label, not a calibrated probability; the model did not hear the audio.",
              "output": str(output_path), "segments": []}
    try:
        terms = load_terms(terms_path)
        model = runtime_loader(model_path)
        report["segments"] = correct_segments(segments, model, terms)
        del model
        for segment, decision in zip(segments, report["segments"]):
            decision.update({"start_timestamp": segment.get("start_timestamp"),
                             "end_timestamp": segment.get("end_timestamp"),
                             "speaker": segment.get("speaker"),
                             "word_timestamps": "unavailable_after_text_correction"})
        report["status"] = ("partial" if any(item.get("status") == "validation_failed"
                                              for item in report["segments"]) else "complete")
        output_text = render(segments, original_text, raw_path)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        output_text = original_text
        # Produce segment-level unchanged decisions even when loading/inference fails.
        report["segments"] = [{"segment_id": index, "original": item["text"],
                                "corrected": item["text"], "changes": [],
                                "status": "validation_failed", "error": report["error"],
                                "start_timestamp": item.get("start_timestamp"),
                                "end_timestamp": item.get("end_timestamp"),
                                "speaker": item.get("speaker"),
                                "word_timestamps": "unavailable_after_text_correction"}
                               for index, item in enumerate(segments, 1)]
    output_path.write_text(output_text, encoding="utf-8")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report, output_path, report_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_transcript", help="Existing raw TXT or SRT; no ASR/audio is loaded")
    parser.add_argument("--model", required=True, help="Path to a local Qwen3-4B GGUF")
    parser.add_argument("--terms", default=str(DEFAULT_TERMS))
    parser.add_argument("--output")
    parser.add_argument("--report")
    parser.add_argument("--srt", help="Raw SRT to rewrite with the same segment corrections")
    parser.add_argument("--output-dir", default="output", help="Directory for corrected transcripts and reports")
    args = parser.parse_args()
    raw = Path(args.raw_transcript)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_name = raw.stem.replace("_raw", "")
    output_path = args.output or output_dir / (base_name + "_corrected" + raw.suffix)
    report_output = args.report or output_dir / (base_name + "_correction.json")
    report, output, report_path = correct_file(args.raw_transcript, args.model, args.terms,
                                                output_path, report_output)
    srt_path = Path(args.srt) if args.srt else raw.with_name(raw.stem.replace("_raw", "") + "_raw.srt")
    final_srt = None
    if srt_path.is_file():
        final_name = (srt_path.name[:-8] + "_final.srt" if srt_path.name.endswith("_raw.srt")
                      else srt_path.stem + "_final.srt")
        final_srt = output_dir / final_name
        write_srt_from_decisions(srt_path, report["segments"], final_srt)
    from keyword_analysis import analyze_transcript_pair
    _, keyword_json, keyword_csv = analyze_transcript_pair(
        raw, output, report_path)
    base = output.with_name(output.stem.replace("_corrected", ""))
    quality_path = base.with_name(base.name + "_quality.json")
    quality = {"status": "complete", "verified": False,
               "correction_status": report["status"], "correction_model": report["model"],
               "word_timestamps_status": "unavailable_after_text_correction",
               "timestamp_note": "Original segment boundaries are preserved; corrected word-level timings are not inferred.",
               "outputs": {"raw": str(raw), "corrected": str(output), "correction": str(report_path),
                           "keyword_json": str(keyword_json), "keyword_csv": str(keyword_csv),
                           "quality": str(quality_path)}}
    if final_srt:
        quality["outputs"]["srt"] = str(final_srt)
    quality_path.write_text(json.dumps(quality, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Keyword reports: {keyword_json}, {keyword_csv}")
    print(f"Quality report: {quality_path}")
    print(f"Correction status: {report['status']}; output: {output}; report: {report_path}")


if __name__ == "__main__":
    main()
