import unittest

from english_terms import format_english_words


class EnglishTermTests(unittest.TestCase):
    def test_known_english_terms_use_latin_letters(self):
        text = "হ্যালো আমি ওই ডেটা এনালিটিক্স কোর্সটা দেখছিলাম। অফিস ফোর্থ ফ্লোরে।"
        result = format_english_words(text)
        self.assertIn("Hello", result)
        self.assertIn("Data Analytics", result)
        self.assertIn("courseটা", result)
        self.assertIn("office", result)

    def test_bengali_word_and_existing_english_unchanged(self):
        text = "আমি কলকাতা থেকে বলছি। Data Analytics course"
        self.assertEqual(format_english_words(text), text)


if __name__ == "__main__":
    unittest.main()
