"""Unit tests for fallback text, follow-up queries, and prompt construction."""

from __future__ import annotations

import unittest

from app.config import load_settings
from app.qa import (
    Turn,
    build_messages,
    build_retrieval_query,
    fallback_message,
    invented_detail,
    is_followup,
)
from app.retrieve import RetrievedChunk


def sample_chunk(text: str = "Nikhil Subedi is CEO and Founder.") -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        source="https://neutrotex.com/about-us",
        title="About Neutrotex",
        source_type="website",
        chunk_index=0,
        score=0.76,
    )


class Phase2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_settings(use_workspace=False)

    def test_fallback_mentions_company_email(self) -> None:
        message = fallback_message(self.settings)
        self.assertIn("don't know", message.lower())
        self.assertIn("info@neutrotex.com", message)

    def test_followup_query_includes_previous_question(self) -> None:
        history = [Turn(user="Who is the CEO of Neutrotex?", assistant="Nikhil Subedi is the CEO.")]
        self.assertTrue(is_followup("Where did he study?"))
        query = build_retrieval_query("Where did he study?", history, self.settings)
        self.assertIn("Who is the CEO of Neutrotex?", query)
        self.assertIn("Where did he study?", query)

    def test_short_standalone_question_is_not_a_followup(self) -> None:
        self.assertFalse(is_followup("How can I contact Neutrotex?"))

    def test_standalone_question_is_not_expanded(self) -> None:
        history = [Turn(user="Who is the CEO of Neutrotex?", assistant="Nikhil Subedi is the CEO.")]
        question = "What services does Neutrotex offer to clients?"
        self.assertFalse(is_followup(question))
        self.assertEqual(build_retrieval_query(question, history, self.settings), question)

    def test_prompt_includes_context_and_memory(self) -> None:
        history = [Turn(user="Who is the CEO?", assistant="Nikhil Subedi is the CEO and Founder.")]
        messages = build_messages(self.settings, "Where did he study?", [sample_chunk()], history)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("only from the company context", messages[0]["content"])
        self.assertIn("2 to 4", messages[0]["content"])
        self.assertIn("Never invent prices", messages[0]["content"])
        self.assertEqual(messages[1]["content"], "Who is the CEO?")
        self.assertIn("Nikhil Subedi is CEO and Founder.", messages[-1]["content"])
        self.assertIn("Where did he study?", messages[-1]["content"])

    def test_invented_price_is_rejected(self) -> None:
        chunk = sample_chunk("CarbonRP helps teams record emissions.")
        self.assertTrue(invented_detail("CarbonRP costs $499 per month.", [chunk], self.settings))
        self.assertFalse(invented_detail("CarbonRP helps teams record emissions.", [chunk], self.settings))

    def test_retrieval_defaults_match_phase_2(self) -> None:
        self.assertEqual(self.settings.retrieval.top_k, 4)
        self.assertEqual(self.settings.llm.memory_turns, 4)
        self.assertEqual(self.settings.llm.model, "qwen2.5:3b-instruct")


if __name__ == "__main__":
    unittest.main()
