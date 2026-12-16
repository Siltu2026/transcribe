"""Measure candidate-bound correction against manually verified Bengali text."""

import argparse
import copy
import json
import re
import unicodedata
from pathlib import Path

from context_correction import apply_context_correction, text_from_spans
from dual_asr import normalized, tokens


def clean_lines(text):
    lines = []
    for line in text.splitlines():
        if re.fullmatch(r"\d+", line.strip()) or re.fullmatch(
                r"\d\d:\d\d:\d\d,\d+\s*-->\s*\d\d:\d\d:\d\d,\d+", line.strip()):
            continue
        line = re.sub(r"^\[\d+:\d+\]\s*", "", line)
        line = re.sub(r"^(?:\[Speaker \d+\]|Speaker \d+:|Person \d+:|Unknown:)\s*", "", line)
        lines.append(line.strip())
    return " ".join(line for line in lines if line)


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def metrics(reference, hypothesis):
    reference = unicodedata.normalize("NFKC", clean_lines(reference))
    hypothesis = unicodedata.normalize("NFKC", clean_lines(hypothesis))
    ref_words = [normalized(t) for t in tokens(reference) if normalized(t)]
    hyp_words = [normalized(t) for t in tokens(hypothesis) if normalized(t)]
    ref_chars = list(" ".join(ref_words))
    hyp_chars = list(" ".join(hyp_words))
    return {"wer": distance(ref_words, hyp_words) / max(1, len(ref_words)),
            "cer": distance(ref_chars, hyp_chars) / max(1, len(ref_chars)),
            "reference_words": len(ref_words)}


def benchmark(comparison_path, reference_path, model_names=("mt5", "mbart")):
    comparison = json.loads(Path(comparison_path).read_text(encoding="utf-8"))
    reference = Path(reference_path).read_text(encoding="utf-8")
    a_chunks = [{"start": item["start"], "end": item["end"], "text": item["model_a"]}
                for item in comparison]
    b_chunks = [{"start": item["start"], "end": item["end"], "text": item["model_b"]}
                for item in comparison]
    baseline = " ".join(text_from_spans(item["spans"]) for item in comparison)
    report = {"reference": str(reference_path), "comparison": str(comparison_path),
              "model_a": metrics(reference, " ".join(c["text"] for c in a_chunks)),
              "model_b": metrics(reference, " ".join(c["text"] for c in b_chunks)),
              "baseline": metrics(reference, baseline), "correction_models": {}}
    for name in model_names:
        try:
            corrected, detail = apply_context_correction(
                copy.deepcopy(comparison), a_chunks, b_chunks, name)
            text = " ".join(text_from_spans(item["spans"]) for item in corrected)
            score = metrics(reference, text)
            score["changed_spans"] = detail["changed_spans"]
            score["wer_change_vs_baseline"] = score["wer"] - report["baseline"]["wer"]
            score["cer_change_vs_baseline"] = score["cer"] - report["baseline"]["cer"]
            score["status"] = detail["status"]
        except Exception as error:
            score = {"status": "unavailable", "error": f"{type(error).__name__}: {error}"}
        report["correction_models"][name] = score
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True, help="Two-model comparison JSON")
    parser.add_argument("--reference", required=True, help="Manually verified Bengali transcript")
    parser.add_argument("--output", default="correction_benchmark.json")
    args = parser.parse_args()
    report = benchmark(args.comparison, args.reference)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Benchmark saved to {args.output}")
