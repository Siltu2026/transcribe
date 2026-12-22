"""Compare raw/corrected transcripts and keyword recovery against a verified reference."""

import argparse
import json
from pathlib import Path

from benchmark_correction import metrics
from keyword_analysis import analyze_segments, load_keywords


def keyword_scores(reference, hypothesis, config):
    reference_counts = {item["keyword"]: item["count"] for item in
                        analyze_segments([{"text": reference}], config)["keywords"]}
    hypothesis_counts = {item["keyword"]: item["count"] for item in
                         analyze_segments([{"text": hypothesis}], config)["keywords"]}
    rows = []
    total_correct = total_predicted = total_reference = 0
    for keyword, expected in reference_counts.items():
        predicted = hypothesis_counts[keyword]
        correct = min(expected, predicted)
        precision = correct / predicted if predicted else (1.0 if expected == 0 else 0.0)
        recall = correct / expected if expected else (1.0 if predicted == 0 else 0.0)
        rows.append({"keyword": keyword, "reference_count": expected, "hypothesis_count": predicted,
                     "precision": precision, "recall": recall})
        total_correct += correct
        total_predicted += predicted
        total_reference += expected
    return {"per_keyword": rows,
            "micro_precision": total_correct / total_predicted if total_predicted else 1.0,
            "micro_recall": total_correct / total_reference if total_reference else 1.0}


def benchmark(raw_path, reference_path, corrected_path=None, config_path=None):
    config = load_keywords(config_path) if config_path else load_keywords()
    reference = Path(reference_path).read_text(encoding="utf-8")
    raw = Path(raw_path).read_text(encoding="utf-8")
    result = {"reference": str(reference_path), "raw": {
        **metrics(reference, raw), "keyword_scores": keyword_scores(reference, raw, config)}}
    if corrected_path:
        corrected = Path(corrected_path).read_text(encoding="utf-8")
        result["corrected"] = {**metrics(reference, corrected),
                               "keyword_scores": keyword_scores(reference, corrected, config),
                               "wer_change_vs_raw": metrics(reference, corrected)["wer"] - result["raw"]["wer"],
                               "cer_change_vs_raw": metrics(reference, corrected)["cer"] - result["raw"]["cer"]}
    else:
        result["corrected"] = {"status": "not_run"}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--corrected")
    parser.add_argument("--config")
    parser.add_argument("--output", default="transcript_benchmark.json")
    args = parser.parse_args()
    report = benchmark(args.raw, args.reference, args.corrected, args.config)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Benchmark written to {args.output}")


if __name__ == "__main__":
    main()
