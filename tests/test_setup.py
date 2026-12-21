"""Checks for website setup URL handling and the setup page."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from app.config import load_settings
from app.server import create_app
from app.workspace import collection_name_for_url, normalize_start_url, settings_for_site


class SetupTests(unittest.TestCase):
    def test_url_without_scheme_becomes_https(self) -> None:
        self.assertEqual(normalize_start_url("example.com/about"), "https://example.com/about")

    def test_local_addresses_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            normalize_start_url("http://127.0.0.1/")

    def test_site_settings_follow_the_entered_domain(self) -> None:
        base = load_settings(use_workspace=False)
        settings = settings_for_site(
            base,
            name="Example Co",
            start_url="https://www.example.com/",
            contact="hello@example.com",
        )
        self.assertEqual(settings.company.name, "Example Co")
        self.assertEqual(settings.scrape.start_url, "https://www.example.com/")
        self.assertEqual(settings.scrape.allowed_hosts, ("example.com", "www.example.com"))
        self.assertEqual(settings.company.fallback_contact, "hello@example.com")
        self.assertEqual(settings.vector_store.collection_name, collection_name_for_url("https://www.example.com/"))

    def test_setup_page_and_invalid_url(self) -> None:
        client = TestClient(create_app())
        page = client.get("/setup")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Website URL", page.text)
        self.assertNotIn("localhost", page.text)
        response = client.post(
            "/setup",
            json={"url": "http://localhost:8000", "name": "Local", "contact": "info@example.com"},
        )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
