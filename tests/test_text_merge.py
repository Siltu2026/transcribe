import unittest

from text_merge import validate_segment


class TextMergeValidationTests(unittest.TestCase):
    def test_rejects_echo_from_another_segment(self):
        previous = "হ্যালো আমি ফোন করছিলাম ইনস্টিটিউট থেকে"
        current_a = "আপনাদের অফিস কি এসডিএ বিল্ডিং এ"
        current_b = "আপনাদের অফিস কি এসডিএফ বিল্ডিং এ"
        self.assertIsNotNone(validate_segment(previous, current_a, current_b, previous))

    def test_accepts_current_segment_correction(self):
        self.assertIsNone(validate_segment("আপনাদের অফিস কি SDF Building এ",
                                            "আপনাদের অফিস কি এসডিএ বিল্ডিং এ",
                                            "আপনাদের অফিস কি এসডিএফ বিল্ডিং এ"))


if __name__ == "__main__":
    unittest.main()
