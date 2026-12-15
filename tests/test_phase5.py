"""Checks for query logging and evaluation matching."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from app.config import load_settings
from app.evaluate import answer_has_any, answer_has_keywords, is_unknown_answer, load_cases
from app.query_log import log_query
from app.retrieve import RetrievedChunk


class Phase5Tests(unittest.TestCase):
    def test_keyword_matching(self) -> None:
        answer = "Nikhil Subedi is the CEO of the company."
        self.assertTrue(answer_has_keywords(answer, ["Nikhil", "Subedi"]))
        self.assertFalse(answer_has_keywords(answer, ["Nikhil", "Kathmandu"]))
        self.assertTrue(answer_has_any(answer, ["Kathmandu", "CEO"]))
        self.assertTrue(is_unknown_answer("I don't know that from the company information I have."))
        self.assertFalse(is_unknown_answer(answer))

    def test_sample_evaluation_file_has_both_case_types(self) -> None:
        settings = load_settings()
        cases = load_cases(settings.project_root / settings.evaluation.questions_file)
        self.assertGreaterEqual(len(cases.get("questions", [])), 1)
        self.assertGreaterEqual(len(cases.get("out_of_scope", [])), 1)

    def test_query_log_writes_question_sources_and_latency(self) -> None:
        settings = load_settings()
        with tempfile.TemporaryDirectory() as folder:
            logs_dir = Path(folder)
            logged = replace(
                settings,
                paths=replace(settings.paths, logs_dir=logs_dir),
            )
            chunk = RetrievedChunk(
                text="Nikhil Subedi is CEO.",
                source="https://example.com/about",
                title="About",
                source_type="website",
                chunk_index=0,
                score=0.81,
            )
            log_query(
                logged,
                question="Who is the CEO?",
                answer="Nikhil Subedi is the CEO.",
                sources=[chunk],
                channel="test",
                latency={"retrieve_seconds": 0.1, "generate_seconds": 0.4, "total_seconds": 0.6},
            )
            path = logs_dir / logged.logging.filename
            record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(record["question"], "Who is the CEO?")
            self.assertEqual(record["sources"][0]["url"], "https://example.com/about")
            self.assertEqual(record["latency"]["total_seconds"], 0.6)


if __name__ == "__main__":
    unittest.main()
