"""Unit tests for URL handling, robots decisions, and chunking."""

from __future__ import annotations

import unittest
from urllib.robotparser import RobotFileParser

from app.config import load_settings
from app.ingest import chunk_text, make_chunk_id
from app.scrape import is_same_domain, normalize_url, parse_sitemap, should_skip_url


class FakeTokenizer:
    """Whitespace tokenizer used so chunk tests do not download a model."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(token_id) for token_id in token_ids)


class UrlTests(unittest.TestCase):
    def test_normalize_strips_fragment_www_and_tracking(self) -> None:
        url = normalize_url("https://www.neutrotex.com/about-us/?utm_source=news#team")
        self.assertEqual(url, "https://neutrotex.com/about-us")

    def test_relative_link_stays_on_site(self) -> None:
        url = normalize_url("/services/web-development", base="https://neutrotex.com/")
        self.assertEqual(url, "https://neutrotex.com/services/web-development")
        self.assertTrue(is_same_domain(url or "", ["neutrotex.com", "www.neutrotex.com"]))

    def test_external_domain_is_rejected_by_same_domain_check(self) -> None:
        url = normalize_url("https://www.linkedin.com/company/neutrotex/")
        self.assertIsNotNone(url)
        self.assertFalse(is_same_domain(url or "", ["neutrotex.com"]))

    def test_mailto_is_ignored(self) -> None:
        self.assertIsNone(normalize_url("mailto:info@neutrotex.com"))

    def test_blog_and_portfolio_are_included_by_default(self) -> None:
        settings = load_settings(use_workspace=False)
        self.assertFalse(should_skip_url("https://neutrotex.com/blog/registered-program-developer-nepal", settings.scrape))
        self.assertFalse(should_skip_url("https://neutrotex.com/portfolio/carbonrp", settings.scrape))
        self.assertTrue(should_skip_url("https://neutrotex.com/images/logo.png", settings.scrape))

    def test_sitemap_parser_reads_page_locations(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
        <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
          <url><loc>https://neutrotex.com/about-us</loc></url>
          <url><loc>https://neutrotex.com/contact-us</loc></url>
        </urlset>
        """
        pages, nested = parse_sitemap(xml, "https://neutrotex.com/sitemap.xml")
        self.assertEqual(pages, ["https://neutrotex.com/about-us", "https://neutrotex.com/contact-us"])
        self.assertEqual(nested, [])

    def test_robots_parser_allows_public_pages(self) -> None:
        parser = RobotFileParser()
        parser.parse(["User-agent: *", "Allow: /"])
        self.assertTrue(parser.can_fetch("NeutrotexLocalAssistant/1.0", "https://neutrotex.com/about-us"))


class ChunkTests(unittest.TestCase):
    def test_chunks_overlap_and_stay_near_the_size_limit(self) -> None:
        sentences = [f"Sentence number {index} describes a Neutrotex service." for index in range(40)]
        text = " ".join(sentences)
        chunks = chunk_text(text, FakeTokenizer(), chunk_size=40, overlap=10, min_chars=20)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.split()), 40)
        first_tail = chunks[0].split()[-6:]
        self.assertTrue(any(token in chunks[1] for token in first_tail))

    def test_chunk_ids_are_stable(self) -> None:
        first = make_chunk_id("https://neutrotex.com/about-us", 0, "About Neutrotex")
        second = make_chunk_id("https://neutrotex.com/about-us", 0, "About Neutrotex")
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
