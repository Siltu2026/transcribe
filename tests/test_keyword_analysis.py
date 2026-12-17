import csv
import json
import tempfile
import unittest
from pathlib import Path

from keyword_analysis import analyze_file, analyze_segments, analyze_transcript_pair


class KeywordAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.config = [
            {"keyword": "course", "aliases": ["courses"]},
            {"keyword": "AI", "aliases": ["এআই"]},
            {"keyword": "Digital marketing", "aliases": []},
            {"keyword": "Karmick Institute", "aliases": ["Karmick Institute", "কার্মিক ইনস্টিটিউট"]},
            {"keyword": "job", "aliases": []},
            {"keyword": "not present", "aliases": []},
        ]

    def test_exact_case_insensitive_punctuation_and_phrases(self):
        segments = [{"text": "COURSE, coursework; AI said. digital   MARKETING! job jobs.",
                     "start": 12, "end": 18, "speaker": "SPEAKER_1", "approximate": True}]
        report = analyze_segments(segments, self.config)
        by_name = {row["keyword"]: row for row in report["keywords"]}
        self.assertEqual(by_name["course"]["count"], 1)
        self.assertEqual(by_name["AI"]["count"], 1)
        self.assertEqual(by_name["Digital marketing"]["count"], 1)
        self.assertEqual(by_name["job"]["count"], 1)
        self.assertEqual(by_name["job"]["occurrences"][0]["matched_text"], "job")
        self.assertEqual(by_name["not present"]["count"], 0)
        self.assertEqual(by_name["Digital marketing"]["speaker_counts"], {"SPEAKER_1": 1})
        self.assertEqual(by_name["course"]["occurrences"][0]["timestamp"], 12)
        self.assertTrue(by_name["course"]["occurrences"][0]["approximate"])

    def test_aliases_and_bengali_english_mixed_text(self):
        report = analyze_segments([{"text": "আমি কার্মিক ইনস্টিটিউট থেকে বলছি, AI course আছে।", "start": 3}], self.config)
        by_name = {row["keyword"]: row for row in report["keywords"]}
        self.assertEqual(by_name["Karmick Institute"]["occurrences"][0]["matched_text"], "কার্মিক ইনস্টিটিউট")
        self.assertEqual(by_name["Karmick Institute"]["occurrences"][0]["match_type"], "alias")
        self.assertEqual(by_name["course"]["count"], 1)

    def test_occurrence_has_segment_id_match_type_and_timestamp_fallback(self):
        report = analyze_segments([{"text": "Course, courses.", "segment_id": 27,
                                    "start_timestamp": 8.5, "end_timestamp": 11.0,
                                    "speaker": "SPEAKER_1", "approximate": True}],
                                  [{"keyword": "course", "aliases": ["courses"]}])
        item = report["keywords"][0]
        self.assertEqual(item["count"], 2)
        self.assertEqual([row["match_type"] for row in item["occurrences"]], ["exact", "alias"])
        self.assertEqual([row["segment_id"] for row in item["occurrences"]], [27, 27])
        self.assertEqual(item["occurrences"][1]["timestamp"], 8.5)
        self.assertEqual(item["occurrences"][1]["end_timestamp"], 11.0)
        self.assertEqual(item["occurrences"][1]["speaker"], "SPEAKER_1")

    def test_alias_overlap_is_counted_once_and_speakers_are_separate(self):
        config = [{"keyword": "Digital marketing", "aliases": ["marketing", "Digital marketing"]}]
        report = analyze_segments([
            {"text": "Digital marketing", "start": 4, "end": 8, "speaker": "Person 1"},
            {"text": "marketing", "start": 9, "end": 11, "speaker": "Person 2"},
        ], config)["keywords"][0]
        self.assertEqual(report["count"], 2)
        self.assertEqual(report["speaker_counts"], {"Person 1": 1, "Person 2": 1})

    def test_saved_transcript_reports_include_zero_keywords_and_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            transcript = Path(folder) / "call_final.txt"
            config = Path(folder) / "keywords.json"
            transcript.write_text("[00:12] Person 1: Course, AI course.\n", encoding="utf-8")
            config.write_text(json.dumps({"keywords": self.config}, ensure_ascii=False), encoding="utf-8")
            report, json_path, csv_path = analyze_file(transcript, config)
            self.assertEqual(report["total_matches"], 3)
            self.assertEqual(report["recording"], "call_final.txt")
            course_match = report["keywords"][0]["occurrences"][0]
            self.assertEqual(course_match["segment_id"], 1)
            self.assertEqual(course_match["match_type"], "exact")
            self.assertTrue(json_path.exists())
            summary = json_path.with_name(json_path.name.replace("_keyword_report.json", "_keyword_summary.txt"))
            self.assertEqual(summary.read_text(encoding="utf-8").splitlines()[1], "course: 2")
            self.assertNotIn("not present", summary.read_text(encoding="utf-8"))
            with csv_path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(any(row["keyword"] == "not present" and row["count"] == "0" for row in rows))
            self.assertTrue(any(row["keyword"] == "course" and row["segment_id"] == "1"
                                and row["match_type"] == "exact" for row in rows))

    def test_srt_segment_timestamp_is_not_marked_approximate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "saved.srt"
            path.write_text("1\n00:00:03,500 --> 00:00:06,000\nSPEAKER_1: AI course\n", encoding="utf-8")
            from keyword_analysis import read_transcript
            row = analyze_segments(read_transcript(path), self.config)["keywords"][1]["occurrences"][0]
            self.assertEqual(row["timestamp"], 3.5)
            self.assertEqual(row["end_timestamp"], 6.0)
            self.assertFalse(row["approximate"])

    def test_raw_recovered_and_possible_matches_are_separated(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw, corrected, correction, config = (root / "call_raw.txt", root / "call_corrected.txt",
                                                   root / "call_correction.json", root / "terms.json")
            raw.write_text("[00:05] Person 1: curmic istiture থেকে বলছি\n", encoding="utf-8")
            corrected.write_text("[00:05] Person 1: Karmick Institute থেকে বলছি\n", encoding="utf-8")
            config.write_text(json.dumps({"keywords": [{"keyword": "Karmick Institute", "aliases": []}]},
                                          ensure_ascii=False), encoding="utf-8")
            correction.write_text(json.dumps({"segments": [{"possible_text": "Karmick Institute থেকে বলছি"}]}),
                                  encoding="utf-8")
            report, _, _ = analyze_transcript_pair(raw, corrected, correction, config)
            item = report["keywords"][0]
            self.assertEqual(report["total_matches_raw"], 0)
            self.assertEqual(report["total_matches_corrected"], 1)
            self.assertEqual(item["recovered_count"], 1)
            self.assertEqual(item["possible_uncertain_count"], 1)
            occurrence = item["occurrences"][0]
            self.assertEqual((occurrence["segment_id"], occurrence["match_type"],
                              occurrence["speaker"], occurrence["start_timestamp"]),
                             (1, "exact", "Person 1", 5))
            summary = root / "call_keyword_summary.txt"
            self.assertIn("Karmick Institute: 0 -> 1", summary.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
