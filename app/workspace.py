"""Persist the website chosen in the setup screen and derive crawl settings."""

from __future__ import annotations

import ipaddress
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from app.config import Settings

WORKSPACE_NAME = "workspace.json"
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def workspace_path(settings: Settings) -> Path:
    return settings.paths.data_dir / WORKSPACE_NAME


def load_workspace(settings: Settings) -> dict[str, Any] | None:
    path = workspace_path(settings)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or not payload.get("start_url"):
        return None
    return payload


def save_workspace(settings: Settings, payload: dict[str, Any]) -> None:
    path = workspace_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def normalize_start_url(value: str) -> str:
    raw = value.strip()
    if not raw:
        raise ValueError("Enter a website URL.")
    if "://" not in raw:
        raw = "https://" + raw
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Use an http or https website URL.")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("The website URL is missing a domain.")
    if host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".local"):
        raise ValueError("Enter a public company website, not a local address.")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None and (address.is_private or address.is_loopback or address.is_link_local):
        raise ValueError("Enter a public company website, not a private address.")
    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    return f"https://{host}{path}"


def hosts_for_url(start_url: str) -> tuple[str, ...]:
    host = (urlparse(start_url).hostname or "").lower()
    bare = host[4:] if host.startswith("www.") else host
    return (bare, f"www.{bare}")


def collection_name_for_url(start_url: str) -> str:
    host = (urlparse(start_url).hostname or "site").lower()
    bare = host[4:] if host.startswith("www.") else host
    slug = re.sub(r"[^a-z0-9]+", "_", bare).strip("_") or "site"
    return f"{slug}_kb"[:60]


def company_name_from_url(start_url: str) -> str:
    host = (urlparse(start_url).hostname or "Company").lower()
    bare = host[4:] if host.startswith("www.") else host
    label = bare.split(".")[0]
    return label.replace("-", " ").title() or "Company"


def validate_contact(value: str) -> str:
    contact = value.strip()
    if not contact:
        raise ValueError("Enter a contact email or phone number for questions the site does not answer.")
    if "@" in contact and not EMAIL_RE.match(contact):
        raise ValueError("Enter a valid contact email address.")
    return contact


def settings_for_site(
    base: Settings,
    *,
    name: str,
    start_url: str,
    contact: str,
) -> Settings:
    """Return settings pointed at one company website."""
    url = normalize_start_url(start_url)
    company_name = name.strip() or company_name_from_url(url)
    fallback = validate_contact(contact)
    hosts = hosts_for_url(url)
    parsed = urlparse(url)
    sitemap = f"https://{parsed.hostname}/sitemap.xml"
    return replace(
        base,
        company=replace(
            base.company,
            name=company_name,
            contact_email=fallback if "@" in fallback else base.company.contact_email,
            fallback_contact=fallback,
        ),
        scrape=replace(
            base.scrape,
            start_url=url,
            allowed_hosts=hosts,
            sitemap_url=sitemap,
            user_agent=f"LocalCompanyAssistant/1.0 (local knowledge base; contact {fallback})",
        ),
        vector_store=replace(
            base.vector_store,
            collection_name=collection_name_for_url(url),
        ),
    )


def apply_workspace(settings: Settings) -> Settings:
    workspace = load_workspace(settings)
    if workspace is None:
        return settings
    return settings_for_site(
        settings,
        name=str(workspace.get("name", "")),
        start_url=str(workspace.get("start_url", "")),
        contact=str(workspace.get("contact", settings.company.fallback_contact)),
    )
