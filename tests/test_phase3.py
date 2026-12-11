"""Unit tests for speech text cleaning and sentence splitting."""

from __future__ import annotations

import unittest

from app.speech_text import clean_for_speech, split_sentences, take_complete_sentences


class Phase3Tests(unittest.TestCase):
    def test_cleaner_removes_markdown_urls_and_symbols(self) -> None:
        text = "See **CarbonRP** at https://neutrotex.com/portfolio/carbonrp and email info@neutrotex.com."
        cleaned = clean_for_speech(text)
        self.assertNotIn("https://", cleaned)
        self.assertNotIn("**", cleaned)
        self.assertNotIn("@", cleaned)
        self.assertIn("CarbonRP", cleaned)
        self.assertIn("info at neutrotex dot com", cleaned)

    def test_split_sentences_keeps_spoken_units(self) -> None:
        sentences = split_sentences("Nikhil Subedi is the CEO. He founded Neutrotex.")
        self.assertEqual(sentences, ["Nikhil Subedi is the CEO.", "He founded Neutrotex."])

    def test_streaming_buffer_waits_for_a_finished_sentence(self) -> None:
        ready, rest = take_complete_sentences("Nikhil Subedi is the CEO. He founded")
        self.assertEqual(ready, ["Nikhil Subedi is the CEO."])
        self.assertEqual(rest, "He founded")


if __name__ == "__main__":
    unittest.main()
