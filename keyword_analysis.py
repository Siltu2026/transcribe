"""Deterministic keyword frequency analysis for timestamped transcripts."""

import argparse
import csv
import difflib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).with_name("keyword_config.json")
STAMP = re.compile(r"^\[(\d{1,}):(\d{2})(?::(\d{2})(?:[,.](\d{1,3}))?)?\]\s*(.*)$")
SRT_TIME = re.compile(r"^(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})$")


def _key_char(char):
    return char.isalnum() or unicodedata.category(char).startswith("M")


def _tokens(text):
    """Return normalized tokens with original character offsets."""
    found = []
    start = None
    for index, char in enumerate(text):
        if _key_char(char):
            if start is None:
                start = index
        elif start is not None:
            raw = text[start:index]
            found.append((unicodedata.normalize("NFKC", raw).casefold(), start, index))
            start = None
    if start is not None:
        raw = text[start:]
        found.append((unicodedata.normalize("NFKC", raw).casefold(), start, len(text)))
    return found


def _latin_token(token):
    """Phonetic matching is deliberately limited to Latin-script words."""
    return bool(token) and all(ord(char) < 128 for char in token) and any(char.isalpha() for char in token)


def _phonetic_key(token):
    """Coarse English sound key; used only as a second-pass safety check."""
    token = re.sub(r"[^a-z]", "", token.casefold())
    # Common substitutions made by Bengali/English ASR output.
    token = re.sub(r"ph", "f", token)
    token = re.sub(r"ck|qu|c|q", "k", token)
    token = re.sub(r"z", "s", token)
    token = re.sub(r"v", "w", token)
    token = re.sub(r"d", "t", token)
    token = re.sub(r"b", "p", token)
    token = re.sub(r"([aeiou])\\1+", r"\\1", token)
    return re.sub(r"[aeiou]", "", token)


def _similar_english(observed, expected):
    """Return a conservative similarity score, or None for non-English/short words."""
    if not (_latin_token(observed) and _latin_token(expected)):
        return None
    observed = observed.casefold()
    expected = expected.casefold()
    if len(expected) < 3 or len(observed) < 2:
        return None  # prevents dangerous matches such as AI/is/of
    if len(expected) == 3 and len(observed) == 2:
        # Whisper may drop one repeated vowel in short phrase components,
        # e.g. ``IIT`` -> ``it``. This is only reached for a phrase because
        # two-letter standalone keywords remain rejected below.
        if expected[0] != observed[0] or difflib.SequenceMatcher(None, observed, expected).ratio() < 0.75:
            return None
    if observed[0] != expected[0]:
        # Permit common k/c, v/w, and similar phonetic substitutions, but
        # still reject words with unrelated initial sounds.
        observed_initial = _phonetic_key(observed)[:1]
        expected_initial = _phonetic_key(expected)[:1]
        if not observed_initial or observed_initial != expected_initial:
            return None
    ratio = difflib.SequenceMatcher(None, observed, expected).ratio()
    sound_observed, sound_expected = _phonetic_key(observed), _phonetic_key(expected)
    sound_match = bool(sound_observed and sound_observed == sound_expected)
    sound_ratio = difflib.SequenceMatcher(None, sound_observed, sound_expected).ratio() if sound_observed and sound_expected else 0
    # Longer names often lose their first consonant in Bengali ASR (for
    # example ``curmic`` for ``Karmick``), so an identical consonant skeleton
    # is enough at a lower edit-ratio threshold.
    threshold = 0.64 if len(expected) <= 4 else (0.60 if len(expected) >= 6 else 0.72)
    if (ratio >= (0.80 if len(expected) >= 8 else 0.86)
            or (sound_match and ratio >= threshold)
            # Allows phrase components such as ``patna`` -> ``partner``
            # when their consonant skeleton remains strongly similar.
            or (len(expected) >= 4 and sound_ratio >= 0.75 and ratio >= 0.55)):
        return ratio
    return None


def _seconds(hours, minutes, seconds, millis="0"):
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds or 0) + int((millis or "0").ljust(3, "0")) / 1000


def _read_txt(path):
    segments = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        match = STAMP.match(line)
        if not match:
            if segments:
                segments[-1]["text"] += " " + line
            elif line.strip():
                segments.append({"segment_id": len(segments) + 1, "start": None,
                                 "start_timestamp": None, "end": None,
                                 "end_timestamp": None, "speaker": None,
                                 "text": line, "approximate": True})
            continue
        h_or_m, m_or_s, sec, ms, body = match.groups()
        if sec is None:  # [MM:SS]
            start = int(h_or_m) * 60 + int(m_or_s)
        else:  # [HH:MM:SS,mmm]
            start = _seconds(h_or_m, m_or_s, sec, ms)
        speaker = None
        speaker_match = re.match(r"([^:]{1,80}):\s*(.*)$", body)
        if speaker_match and (speaker_match.group(1).startswith("Person ") or
                              speaker_match.group(1).startswith("SPEAKER_") or
                              speaker_match.group(1) == "Unknown"):
            speaker, body = speaker_match.groups()
        segments.append({"segment_id": len(segments) + 1, "start": start,
                         "start_timestamp": start, "end": None,
                         "end_timestamp": None, "speaker": speaker,
                         "text": body, "approximate": True})
    return segments


def _read_srt(path):
    content = Path(path).read_text(encoding="utf-8-sig")
    segments = []
    blocks = re.split(r"\n\s*\n", content.strip()) if content.strip() else []
    for block in blocks:
        lines = block.splitlines()
        time_line = next((line for line in lines if SRT_TIME.match(line.strip())), None)
        if not time_line:
            continue
        m = SRT_TIME.match(time_line.strip())
        start = _seconds(m[1], m[2], m[3], m[4])
        end = _seconds(m[5], m[6], m[7], m[8])
        i = lines.index(time_line)
        text = " ".join(lines[i + 1:]).strip()
        speaker = None
        speaker_match = re.match(r"([^:]{1,80}):\s*(.*)$", text)
        if speaker_match and (speaker_match[1].startswith("Person ") or
                              speaker_match[1].startswith("SPEAKER_") or speaker_match[1] == "Unknown"):
            speaker, text = speaker_match.groups()
        segments.append({"segment_id": len(segments) + 1, "start": start,
                         "start_timestamp": start, "end": end,
                         "end_timestamp": end, "speaker": speaker,
                         "text": text, "approximate": False})
    return segments


def read_transcript(path):
    path = Path(path)
    return _read_srt(path) if path.suffix.lower() == ".srt" else _read_txt(path)


def load_keywords(config_path=DEFAULT_CONFIG):
    data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    keywords = data.get("keywords") if isinstance(data, dict) else None
    if not isinstance(keywords, list):
        raise ValueError("Keyword config must contain a 'keywords' array")
    result = []
    for item in keywords:
        if not isinstance(item, dict) or not isinstance(item.get("keyword"), str) or not item["keyword"].strip():
            raise ValueError("Each keyword must have a nonempty 'keyword' string")
        aliases = item.get("aliases", [])
        if not isinstance(aliases, list) or any(not isinstance(alias, str) for alias in aliases):
            raise ValueError(f"Aliases for {item['keyword']!r} must be a list of strings")
        result.append({"keyword": item["keyword"], "aliases": [item["keyword"], *aliases]})
    return result


def analyze_segments(segments, keyword_config):
    """Match exact/alias phrases, then conservative English phonetic variants."""
    reports = []
    total_matches = 0
    for item in keyword_config:
        keyword = item["keyword"]
        aliases = [keyword, *item.get("aliases", [])]
        patterns = {}
        for alias in aliases:
            tokens = tuple(token[0] for token in _tokens(alias))
            if tokens:
                is_exact = tokens == tuple(token[0] for token in _tokens(keyword))
                if tokens not in patterns or is_exact:
                    patterns[tokens] = {"alias": alias, "match_type": "exact" if is_exact else "alias"}
        ordered = sorted(patterns, key=lambda tokens: (-len(tokens), -sum(map(len, tokens))))
        keyword_tokens = tuple(token[0] for token in _tokens(keyword))
        occurrences = []
        per_speaker = Counter()
        for segment_index, segment in enumerate(segments, 1):
            text = segment.get("text", "")
            tokens = _tokens(text)
            occupied = set()
            for index in range(len(tokens)):
                for pattern in ordered:
                    end = index + len(pattern)
                    if end > len(tokens) or any(pos in occupied for pos in range(index, end)):
                        continue
                    if tuple(token[0] for token in tokens[index:end]) != pattern:
                        continue
                    char_start, char_end = tokens[index][1], tokens[end - 1][2]
                    speaker = segment.get("speaker")
                    start_timestamp = segment.get("start", segment.get("start_timestamp"))
                    end_timestamp = segment.get("end", segment.get("end_timestamp"))
                    occurrence = {
                        "matched_text": text[char_start:char_end],
                        "timestamp": start_timestamp,
                        "start_timestamp": start_timestamp,
                        "end_timestamp": end_timestamp,
                        "speaker": speaker,
                        "segment_id": segment.get("segment_id", segment_index),
                        "match_type": patterns[pattern]["match_type"],
                        "approximate": bool(segment.get("approximate", start_timestamp is not None)),
                    }
                    occurrences.append(occurrence)
                    if speaker:
                        per_speaker[speaker] += 1
                    occupied.update(range(index, end))
                    break
                if any(pos in occupied for pos in range(index, index + 1)):
                    continue
                # Second pass: match a complete English keyword phrase by sound.
                # Bengali-script tokens are never approximated, and short terms
                # such as "AI" require an explicit alias to avoid false positives.
                end = index + len(keyword_tokens)
                if end > len(tokens) or any(pos in occupied for pos in range(index, end)):
                    continue
                observed = tuple(token[0] for token in tokens[index:end])
                scores = [_similar_english(got, want) for got, want in zip(observed, keyword_tokens)]
                if not scores or any(score is None for score in scores):
                    continue
                if len(scores) > 1 and sum(scores) / len(scores) < 0.70:
                    continue
                char_start, char_end = tokens[index][1], tokens[end - 1][2]
                speaker = segment.get("speaker")
                start_timestamp = segment.get("start", segment.get("start_timestamp"))
                end_timestamp = segment.get("end", segment.get("end_timestamp"))
                occurrences.append({
                    "matched_text": text[char_start:char_end],
                    "timestamp": start_timestamp,
                    "start_timestamp": start_timestamp,
                    "end_timestamp": end_timestamp,
                    "speaker": speaker,
                    "segment_id": segment.get("segment_id", segment_index),
                    "match_type": "phonetic",
                    "approximate": bool(segment.get("approximate", start_timestamp is not None)),
                })
                if speaker:
                    per_speaker[speaker] += 1
                occupied.update(range(index, end))
        reports.append({"keyword": keyword, "count": len(occurrences),
                        "speaker_counts": dict(sorted(per_speaker.items())),
                        "occurrences": occurrences})
        total_matches += len(occurrences)
    return {"keywords": reports, "total_matches": total_matches,
            "keywords_not_found": [item["keyword"] for item in reports if item["count"] == 0]}


def analyze_file(transcript_path, config_path=DEFAULT_CONFIG, json_path=None, csv_path=None,
                 output_dir=None):
    transcript_path = Path(transcript_path)
    result = analyze_segments(read_transcript(transcript_path), load_keywords(config_path))
    result["recording"] = transcript_path.name
    output_dir = Path(output_dir) if output_dir else transcript_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = Path(json_path) if json_path else output_dir / (transcript_path.stem.replace("_final", "") + "_keyword_report.json")
    csv_path = Path(csv_path) if csv_path else output_dir / (transcript_path.stem.replace("_final", "") + "_keyword_report.csv")
    summary_path = json_path.with_name(json_path.name.replace("_keyword_report.json", "_keyword_summary.txt"))
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["keyword", "count", "matched_text", "timestamp", "start_timestamp", "end_timestamp", "speaker", "segment_id", "match_type", "approximate"])
        writer.writeheader()
        for item in result["keywords"]:
            if not item["occurrences"]:
                writer.writerow({"keyword": item["keyword"], "count": 0})
            else:
                for occurrence in item["occurrences"]:
                    writer.writerow({"keyword": item["keyword"], "count": item["count"], **occurrence})
    summary_path.write_text(format_keyword_summary(result["keywords"]) + "\n", encoding="utf-8")
    return result, json_path, csv_path


def format_keyword_summary(keywords):
    matched = [item for item in keywords if item["count"]]
    lines = ["Matched keywords:"]
    lines.extend(f"{item['keyword']}: {item['count']}" for item in matched)
    if not matched:
        lines.append("None")
    return "\n".join(lines)


def pair_summary(raw_keywords, corrected_keywords):
    corrected_by_name = {item["keyword"]: item for item in corrected_keywords}
    lines = ["Keyword matches (raw -> corrected):"]
    matched = []
    for raw in raw_keywords:
        corrected = corrected_by_name[raw["keyword"]]
        if raw["count"] or corrected["count"]:
            matched.append((raw["keyword"], raw["count"], corrected["count"]))
    lines.extend(f"{name}: {raw_count} -> {corrected_count}"
                 for name, raw_count, corrected_count in matched)
    if not matched:
        lines.append("None")
    return "\n".join(lines)


def analyze_transcript_pair(raw_path, corrected_path, correction_report_path,
                            config_path=DEFAULT_CONFIG, json_path=None, csv_path=None):
    """Report raw, confirmed corrected and possible uncertain keyword matches."""
    from transcript_correction import parse_transcript

    config = load_keywords(config_path)
    raw_segments, _ = parse_transcript(raw_path)
    corrected_segments, _ = parse_transcript(corrected_path)
    raw_result = analyze_segments(raw_segments, config)
    corrected_result = analyze_segments(corrected_segments, config)
    raw_index = {}
    for item in raw_result["keywords"]:
        raw_index[item["keyword"]] = Counter(
            (occ["matched_text"].casefold(), occ["speaker"], occ["timestamp"])
            for occ in item["occurrences"])
    for item in raw_result["keywords"]:
        item["source"] = "raw"
        for occ in item["occurrences"]:
            occ.update({"source": "raw", "recovered": False, "uncertain": False})
    for item in corrected_result["keywords"]:
        counts = raw_index.get(item["keyword"], Counter()).copy()
        item["source"] = "corrected"
        item["recovered_count"] = 0
        for occ in item["occurrences"]:
            key = (occ["matched_text"].casefold(), occ["speaker"], occ["timestamp"])
            recovered = counts[key] <= 0
            if not recovered:
                counts[key] -= 1
            item["recovered_count"] += int(recovered)
            occ.update({"source": "corrected", "recovered": recovered, "uncertain": False})

    correction = json.loads(Path(correction_report_path).read_text(encoding="utf-8"))
    possible_segments = []
    for index, decision in enumerate(correction.get("segments", [])):
        proposed = decision.get("possible_text")
        if proposed and index < len(raw_segments):
            possible_segments.append({**raw_segments[index], "text": proposed})
    possible_result = analyze_segments(possible_segments, config)
    possible = {row["keyword"]: row for row in possible_result["keywords"]}
    for item in corrected_result["keywords"]:
        row = possible[item["keyword"]]
        item["possible_uncertain_count"] = row["count"]
        for occ in row["occurrences"]:
            occ.update({"source": "uncertain_candidate", "recovered": False, "uncertain": True})
        item["possible_occurrences"] = row["occurrences"]

    report = {"recording": Path(raw_path).name,
              "raw_keywords": raw_result["keywords"],
              "keywords": corrected_result["keywords"],
              "total_matches_raw": raw_result["total_matches"],
              "total_matches_corrected": corrected_result["total_matches"],
              "keywords_not_found_raw": raw_result["keywords_not_found"],
              "keywords_not_found_corrected": corrected_result["keywords_not_found"],
              "total_possible_uncertain_matches": possible_result["total_matches"]}
    base = Path(corrected_path)
    json_path = Path(json_path) if json_path else base.with_name(base.stem.replace("_corrected", "") + "_keyword_report.json")
    csv_path = Path(csv_path) if csv_path else base.with_name(base.stem.replace("_corrected", "") + "_keyword_report.csv")
    summary_path = json_path.with_name(json_path.name.replace("_keyword_report.json", "_keyword_summary.txt"))
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = ["keyword", "source", "matched_text", "timestamp", "start_timestamp", "end_timestamp",
              "speaker", "segment_id", "match_type", "recovered", "uncertain", "approximate"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for source_name, rows in (("raw", raw_result["keywords"]), ("corrected", corrected_result["keywords"])):
            for item in rows:
                if not item["occurrences"]:
                    writer.writerow({"keyword": item["keyword"], "source": source_name})
                for occurrence in item["occurrences"]:
                    writer.writerow({"keyword": item["keyword"], **occurrence})
                if source_name == "corrected":
                    for occurrence in item["possible_occurrences"]:
                        writer.writerow({"keyword": item["keyword"], **occurrence})
    summary_path.write_text(pair_summary(raw_result["keywords"], corrected_result["keywords"]) + "\n",
                            encoding="utf-8")
    return report, json_path, csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", help="Saved TXT or SRT transcript")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Keyword JSON configuration")
    parser.add_argument("--json", dest="json_path", help="JSON output path")
    parser.add_argument("--csv", dest="csv_path", help="CSV output path")
    parser.add_argument("--output-dir", default="output", help="Directory for generated keyword reports")
    args = parser.parse_args()
    result, json_path, csv_path = analyze_file(args.transcript, args.config, args.json_path,
                                               args.csv_path, args.output_dir)
    summary_path = json_path.with_name(json_path.name.replace("_keyword_report.json", "_keyword_summary.txt"))
    print(f"Analyzed {result['total_matches']} matches; reports: {json_path}, {csv_path}, {summary_path}")
    print(summary_path.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
