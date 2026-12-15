"""API checks for health and text questions."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from app.server import create_app


class Phase4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(create_app())

    def test_health_reports_knowledge_base(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIn(payload["status"], {"ok", "missing_knowledge_base"})
        self.assertIn("ollama", payload)

    def test_index_page_is_served(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Hold to talk", response.text)
        self.assertNotIn("localhost", response.text)

    def test_frontend_script_uses_relative_api_paths(self) -> None:
        response = self.client.get("/static/app.js")
        self.assertEqual(response.status_code, 200)
        self.assertIn("ASSISTANT_API_BASE", response.text)
        self.assertNotIn("localhost", response.text)
        self.assertNotIn("127.0.0.1", response.text)


if __name__ == "__main__":
    unittest.main()
