"""Crawl the company website and extract clean page text."""

from __future__ import annotations

import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Iterable
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser

import requests
import trafilatura
from bs4 import BeautifulSoup

from app.config import ScrapeSettings, Settings

logger = logging.getLogger(__name__)

TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "gclid",
    "fbclid",
}

SKIP_SCHEMES = ("mailto:", "tel:", "javascript:", "data:")


@dataclass
class PageDocument:
    """One extracted source document ready for chunking."""

    source: str
    title: str
    text: str
    source_type: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


class PoliteSession:
    """HTTP session that waits between requests and identifies itself."""

    def __init__(self, settings: ScrapeSettings) -> None:
        self.settings = settings
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": settings.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en",
            }
        )
        self._last_request_at = 0.0
        self.delay_seconds = settings.delay_seconds

    def wait(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        remaining = self.delay_seconds - elapsed
        if self._last_request_at and remaining > 0:
            time.sleep(remaining)

    def get(self, url: str) -> requests.Response:
        self.wait()
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                response = self.session.get(
                    url,
                    timeout=self.settings.request_timeout_seconds,
                    allow_redirects=True,
                )
                self._last_request_at = time.monotonic()
                return response
            except requests.RequestException as exc:
                last_error = exc
                self._last_request_at = time.monotonic()
                logger.warning("Request failed for %s (attempt %s): %s", url, attempt + 1, exc)
                time.sleep(self.delay_seconds)
        assert last_error is not None
        raise last_error


def canonical_host(host: str) -> str:
    host = host.lower().split(":")[0]
    if host.startswith("www."):
        return host[4:]
    return host


def normalize_url(url: str, base: str | None = None) -> str | None:
    """Return a stable absolute URL, or None when the link should not be crawled."""
    if not url:
        return None
    raw = url.strip()
    if not raw or raw.startswith("#"):
        return None
    lowered = raw.lower()
    if lowered.startswith(SKIP_SCHEMES):
        return None
    absolute = urljoin(base, raw) if base else raw
    parsed = urlparse(absolute)
    if parsed.scheme not in {"http", "https"}:
        return None
    host = parsed.hostname or ""
    if not host:
        return None
    netloc = canonical_host(host)
    if parsed.port and parsed.port not in {80, 443}:
        netloc = f"{netloc}:{parsed.port}"
    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    query_pairs = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if key.lower() not in TRACKING_PARAMS
    ]
    query = urlencode(query_pairs, doseq=True)
    scheme = "https" if parsed.scheme in {"http", "https"} else parsed.scheme
    return urlunparse((scheme, netloc, path, "", query, ""))


def is_same_domain(url: str, allowed_hosts: Iterable[str]) -> bool:
    host = canonical_host(urlparse(url).hostname or "")
    allowed = {canonical_host(item) for item in allowed_hosts}
    return host in allowed


def should_skip_url(url: str, settings: ScrapeSettings) -> bool:
    parsed = urlparse(url)
    path = parsed.path.lower()
    if path.startswith("/_next/"):
        return True
    for extension in settings.skip_extensions:
        if path.endswith(extension):
            return True
    if not settings.include_blog and (path == "/blog" or path.startswith("/blog/")):
        return True
    if not settings.include_portfolio and (path == "/portfolio" or path.startswith("/portfolio/")):
        return True
    return False


def load_robots(session: PoliteSession, start_url: str, user_agent: str) -> RobotFileParser:
    parsed = urlparse(start_url)
    robots_url = f"{parsed.scheme}://{parsed.hostname}/robots.txt"
    # robots.txt lives on the public host; fetch it with the original hostname.
    original_host = urlparse(start_url).hostname or parsed.hostname
    robots_url = f"https://{original_host}/robots.txt"
    parser = RobotFileParser()
    parser.set_url(robots_url)
    try:
        response = session.get(robots_url)
        if response.status_code == 404:
            parser.parse(["User-agent: *", "Allow: /"])
            return parser
        response.raise_for_status()
        parser.parse(response.text.splitlines())
        delay = parser.crawl_delay(user_agent)
        if delay:
            session.delay_seconds = max(session.delay_seconds, float(delay))
        logger.info("Loaded robots.txt from %s", robots_url)
    except Exception as exc:
        logger.warning("Could not read robots.txt (%s). Continuing with same-domain crawl.", exc)
        parser.parse(["User-agent: *", "Allow: /"])
    return parser


def allowed_by_robots(parser: RobotFileParser, user_agent: str, url: str) -> bool:
    try:
        return bool(parser.can_fetch(user_agent, url))
    except Exception:
        return True


def parse_sitemap(xml_text: str, base_url: str) -> tuple[list[str], list[str]]:
    """Return page URLs and nested sitemap URLs from a sitemap document."""
    pages: list[str] = []
    nested: list[str] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        logger.warning("Sitemap at %s could not be parsed.", base_url)
        return pages, nested

    def local_name(tag: str) -> str:
        return tag.rsplit("}", 1)[-1].lower()

    root_name = local_name(root.tag)
    for element in root.iter():
        name = local_name(element.tag)
        if name != "loc" or not element.text:
            continue
        loc = element.text.strip()
        parent_is_index = root_name == "sitemapindex"
        if parent_is_index:
            nested.append(loc)
        else:
            pages.append(loc)
    return pages, nested


def discover_sitemap_urls(session: PoliteSession, settings: ScrapeSettings) -> list[str]:
    pending = [settings.sitemap_url]
    seen: set[str] = set()
    found: list[str] = []
    while pending:
        sitemap_url = pending.pop(0)
        if sitemap_url in seen:
            continue
        seen.add(sitemap_url)
        try:
            response = session.get(sitemap_url)
            if response.status_code >= 400:
                logger.warning("Sitemap %s returned HTTP %s", sitemap_url, response.status_code)
                continue
            pages, nested = parse_sitemap(response.text, sitemap_url)
            found.extend(pages)
            pending.extend(nested)
        except Exception as exc:
            logger.warning("Could not read sitemap %s: %s", sitemap_url, exc)
    return found


def extract_links(html: str, page_url: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    links: list[str] = []
    for anchor in soup.find_all("a", href=True):
        normalized = normalize_url(str(anchor["href"]), base=page_url)
        if normalized:
            links.append(normalized)
    canonical = soup.find("link", rel=lambda value: value and "canonical" in value)
    if canonical and canonical.get("href"):
        normalized = normalize_url(str(canonical["href"]), base=page_url)
        if normalized:
            links.append(normalized)
    return links


def page_title(html: str, url: str) -> str:
    """Read the page title from HTML metadata without date parsing."""
    soup = BeautifulSoup(html, "html.parser")
    og_title = soup.find("meta", attrs={"property": "og:title"})
    if og_title and og_title.get("content"):
        title = str(og_title["content"]).strip()
        if title:
            return title
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
        if title:
            return title
    heading = soup.find("h1")
    if heading:
        text = heading.get_text(" ", strip=True)
        if text:
            return text
    return url


def _walk_json_ld(node: Any, facts: list[str]) -> None:
    if isinstance(node, list):
        for item in node:
            _walk_json_ld(item, facts)
        return
    if not isinstance(node, dict):
        return
    node_type = str(node.get("@type", ""))
    if node_type == "Question" or ("name" in node and "acceptedAnswer" in node):
        question = str(node.get("name", "")).strip()
        answer_node = node.get("acceptedAnswer", {})
        answer = ""
        if isinstance(answer_node, dict):
            answer = str(answer_node.get("text", "")).strip()
        elif isinstance(answer_node, str):
            answer = answer_node.strip()
        if question and answer:
            facts.append(f"{question} {answer}")
    for key in ("email", "telephone", "streetAddress", "addressLocality", "postalCode", "addressCountry"):
        value = node.get(key)
        if isinstance(value, list):
            for item in value:
                text = str(item).strip()
                if text:
                    facts.append(f"{key}: {text}")
        elif isinstance(value, str) and value.strip():
            facts.append(f"{key}: {value.strip()}")
    address = node.get("address")
    if isinstance(address, dict):
        _walk_json_ld(address, facts)
    for value in node.values():
        if isinstance(value, (dict, list)):
            _walk_json_ld(value, facts)


def structured_facts(soup: BeautifulSoup, include_org_contact: bool) -> list[str]:
    """Collect contact details and FAQ answers published as JSON-LD."""
    facts: list[str] = []
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string or script.get_text() or ""
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        page_facts: list[str] = []
        _walk_json_ld(payload, page_facts)
        for fact in page_facts:
            if fact.startswith(("email:", "telephone:", "streetAddress:", "addressLocality:", "postalCode:", "addressCountry:")):
                if include_org_contact:
                    facts.append(fact)
            else:
                facts.append(fact)
    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        label = anchor.get_text(" ", strip=True)
        if href.lower().startswith("mailto:"):
            address = href.split(":", 1)[1].split("?", 1)[0].strip()
            if address:
                facts.append(f"Email: {label or address} {address}".strip())
        elif href.lower().startswith("tel:"):
            number = href.split(":", 1)[1].strip()
            if number:
                facts.append(f"Phone: {label or number} {number}".strip())
    unique: list[str] = []
    seen: set[str] = set()
    for fact in facts:
        key = re.sub(r"\s+", " ", fact).strip()
        if key and key.lower() not in seen:
            seen.add(key.lower())
            unique.append(key)
    return unique


def visible_content_lines(html: str) -> list[str]:
    """Return visible body lines after removing navigation, footer, and scripts."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header"]):
        tag.decompose()
    lines: list[str] = []
    for line in soup.get_text("\n", strip=True).splitlines():
        cleaned = re.sub(r"\s+", " ", line).strip()
        if len(cleaned) >= 2:
            lines.append(cleaned)
    return lines


ROLE_HINTS = ("ceo", "cto", "founder", "developer", "engineer", "officer", "strategist", "manager")


def looks_like_person_name(line: str) -> bool:
    if any(char in line for char in "\"“”.,:!?"):
        return False
    parts = line.split()
    if not 2 <= len(parts) <= 4:
        return False
    return all(part[:1].isupper() for part in parts if part)


def team_summary(html: str) -> str:
    """Build short team sentences so role questions can match the people named on the page."""
    lines = visible_content_lines(html)
    facts: list[str] = []
    for index, line in enumerate(lines):
        if len(line) > 80 or "," in line or not any(hint in line.lower() for hint in ROLE_HINTS):
            continue
        if index == 0:
            continue
        name = lines[index - 1]
        if not looks_like_person_name(name):
            continue
        bio = lines[index + 1] if index + 1 < len(lines) else ""
        if bio.isdigit() or looks_like_person_name(bio):
            bio = ""
        facts.append(f"{name} is {line}. {bio}".strip())
    if not facts:
        return ""
    return "Team: " + " ".join(facts)


def enrich_extracted_text(html: str, extracted: str, page_url: str = "") -> str:
    """Add company facts that main-text extraction dropped, such as team names and email."""
    soup = BeautifulSoup(html, "html.parser")
    existing = re.sub(r"\s+", " ", extracted).lower()
    additions: list[str] = []
    include_org_contact = "contact" in page_url.lower()
    for fact in structured_facts(soup, include_org_contact):
        if fact.lower() not in existing:
            additions.append(fact)
            existing += " " + fact.lower()
    missing: list[str] = []
    for line in visible_content_lines(html):
        if line.lower() not in existing:
            missing.append(line)
            existing += " " + line.lower()
    if missing:
        additions.append(" ".join(missing))
    summary = team_summary(html)
    body = extracted.strip()
    if summary and summary.lower() not in existing:
        body = f"{summary}\n\n{body}".strip()
    if not additions:
        return body
    return (body + "\n\n" + "\n".join(additions)).strip()


def extract_main_text(html: str, url: str) -> str:
    text = trafilatura.extract(
        html,
        url=url,
        include_comments=False,
        include_tables=True,
        include_links=False,
        favor_recall=True,
        output_format="txt",
    )
    if not text:
        return ""
    cleaned = re.sub(r"[ \t]+\n", "\n", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def looks_script_rendered(html: str, extracted: str, minimum: int) -> bool:
    if len(extracted) >= minimum:
        return False
    lowered = html.lower()
    script_heavy = lowered.count("<script") >= 3
    has_root = 'id="__next"' in lowered or 'id="root"' in lowered or 'id="app"' in lowered
    return script_heavy or has_root or len(extracted) < minimum


def render_with_playwright(url: str, settings: ScrapeSettings) -> str | None:
    """Render a page in Chromium when static HTML does not contain the main text."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        logger.warning("Playwright is not installed; skipping JavaScript rendering for %s", url)
        return None
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(user_agent=settings.user_agent)
            page.goto(url, wait_until="networkidle", timeout=int(settings.request_timeout_seconds * 1000))
            html = page.content()
            browser.close()
            return html
    except Exception as exc:
        logger.warning("Playwright could not render %s: %s", url, exc)
        return None


def fetch_html(session: PoliteSession, url: str, settings: ScrapeSettings) -> tuple[str, str] | None:
    try:
        response = session.get(url)
    except requests.RequestException as exc:
        logger.warning("Skipping %s after request errors: %s", url, exc)
        return None
    if response.status_code >= 400:
        logger.info("Skipping %s because HTTP %s", url, response.status_code)
        return None
    final_url = normalize_url(response.url) or url
    if not is_same_domain(final_url, settings.allowed_hosts):
        logger.info("Skipping %s because it redirected off-site to %s", url, final_url)
        return None
    content_type = response.headers.get("Content-Type", "").lower()
    if content_type and "html" not in content_type and "xml" not in content_type:
        logger.info("Skipping %s because content type is %s", url, content_type)
        return None
    if len(response.content) > settings.max_response_bytes:
        logger.info("Skipping %s because the response is too large", url)
        return None
    response.encoding = response.encoding or "utf-8"
    return final_url, response.text


def crawl_site(
    settings: Settings,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> list[PageDocument]:
    """Crawl allowed pages and return extracted documents."""
    scrape = settings.scrape
    session = PoliteSession(scrape)
    robots = load_robots(session, scrape.start_url, scrape.user_agent)

    queue: deque[str] = deque()
    queued: set[str] = set()

    def enqueue(candidate: str) -> None:
        normalized = normalize_url(candidate)
        if not normalized or normalized in queued:
            return
        if not is_same_domain(normalized, scrape.allowed_hosts):
            return
        if should_skip_url(normalized, scrape):
            return
        if not allowed_by_robots(robots, scrape.user_agent, normalized):
            logger.info("robots.txt disallows %s", normalized)
            return
        queued.add(normalized)
        queue.append(normalized)

    if on_progress:
        on_progress(
            {
                "stage": "crawl",
                "message": "Checking the website and sitemap.",
                "fetched": 0,
                "extracted": 0,
                "current_url": scrape.start_url,
                "max_pages": scrape.max_pages,
            }
        )
    enqueue(scrape.start_url)
    for sitemap_url in discover_sitemap_urls(session, scrape):
        enqueue(sitemap_url)

    documents: list[PageDocument] = []
    seen_text: set[str] = set()
    visited: set[str] = set()
    fetched_pages = 0

    while queue and fetched_pages < scrape.max_pages:
        url = queue.popleft()
        if url in visited:
            continue
        visited.add(url)
        if on_progress:
            on_progress(
                {
                    "stage": "crawl",
                    "message": f"Reading {url}",
                    "fetched": fetched_pages,
                    "extracted": len(documents),
                    "current_url": url,
                    "max_pages": scrape.max_pages,
                }
            )
        fetched = fetch_html(session, url, scrape)
        if fetched is None:
            continue
        final_url, html = fetched
        fetched_pages += 1
        if final_url not in visited:
            visited.add(final_url)

        text = extract_main_text(html, final_url)
        if scrape.playwright_fallback and looks_script_rendered(html, text, scrape.playwright_min_text_chars):
            logger.info("Trying Playwright for %s", final_url)
            rendered = render_with_playwright(final_url, scrape)
            if rendered:
                rendered_text = extract_main_text(rendered, final_url)
                if len(rendered_text) > len(text):
                    html = rendered
                    text = rendered_text
        text = enrich_extracted_text(html, text, final_url)

        for link in extract_links(html, final_url):
            enqueue(link)

        if len(text) < scrape.min_text_chars:
            logger.info("Skipping text from %s because it is too short", final_url)
            continue

        fingerprint = re.sub(r"\s+", " ", text).strip().lower()
        if fingerprint in seen_text:
            logger.info("Skipping duplicate text from %s", final_url)
            continue
        seen_text.add(fingerprint)

        title = page_title(html, final_url)
        documents.append(
            PageDocument(
                source=final_url,
                title=title,
                text=text,
                source_type="website",
            )
        )
        logger.info("Extracted %s (%s characters)", final_url, len(text))
        if on_progress:
            on_progress(
                {
                    "stage": "crawl",
                    "message": f"Saved {title}",
                    "fetched": fetched_pages,
                    "extracted": len(documents),
                    "current_url": final_url,
                    "max_pages": scrape.max_pages,
                }
            )

    logger.info("Crawl finished with %s documents from %s fetched pages", len(documents), fetched_pages)
    return documents
