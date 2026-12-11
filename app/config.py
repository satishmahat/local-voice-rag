"""Load and resolve settings from the project config.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@dataclass(frozen=True)
class CompanySettings:
    name: str
    contact_email: str
    contact_phones: tuple[str, ...]
    fallback_contact: str


@dataclass(frozen=True)
class PathSettings:
    data_dir: Path
    extra_dir: Path
    raw_dir: Path
    chroma_dir: Path
    logs_dir: Path


@dataclass(frozen=True)
class ScrapeSettings:
    start_url: str
    allowed_hosts: tuple[str, ...]
    sitemap_url: str
    user_agent: str
    request_timeout_seconds: float
    delay_seconds: float
    max_pages: int
    max_response_bytes: int
    min_text_chars: int
    playwright_fallback: bool
    playwright_min_text_chars: int
    include_blog: bool
    include_portfolio: bool
    skip_extensions: tuple[str, ...]


@dataclass(frozen=True)
class ChunkSettings:
    chunk_size_tokens: int
    chunk_overlap_tokens: int
    min_chunk_chars: int


@dataclass(frozen=True)
class EmbeddingSettings:
    model_name: str
    query_prefix: str
    batch_size: int
    normalize: bool
    device: str


@dataclass(frozen=True)
class VectorStoreSettings:
    collection_name: str
    distance: str


@dataclass(frozen=True)
class RetrievalSettings:
    top_k: int
    min_score: float


@dataclass(frozen=True)
class Settings:
    company: CompanySettings
    paths: PathSettings
    scrape: ScrapeSettings
    chunking: ChunkSettings
    embeddings: EmbeddingSettings
    vector_store: VectorStoreSettings
    retrieval: RetrievalSettings
    raw: dict[str, Any]
    project_root: Path


def _as_path(value: str, root: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (root / path).resolve()


def load_settings(config_path: Path | None = None) -> Settings:
    """Read config.yaml and return typed settings with resolved paths."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    root = PROJECT_ROOT
    company_raw = raw.get("company", {})
    paths_raw = raw.get("paths", {})
    scrape_raw = raw.get("scrape", {})
    chunk_raw = raw.get("chunking", {})
    embed_raw = raw.get("embeddings", {})
    store_raw = raw.get("vector_store", {})
    retrieval_raw = raw.get("retrieval", {})

    phones = tuple(str(item) for item in company_raw.get("contact_phones", []))
    hosts = tuple(str(item).lower() for item in scrape_raw.get("allowed_hosts", []))
    extensions = tuple(str(item).lower() for item in scrape_raw.get("skip_extensions", []))

    return Settings(
        company=CompanySettings(
            name=str(company_raw.get("name", "Neutrotex")),
            contact_email=str(company_raw.get("contact_email", "info@neutrotex.com")),
            contact_phones=phones,
            fallback_contact=str(company_raw.get("fallback_contact", "info@neutrotex.com")),
        ),
        paths=PathSettings(
            data_dir=_as_path(str(paths_raw.get("data_dir", "data")), root),
            extra_dir=_as_path(str(paths_raw.get("extra_dir", "data/extra")), root),
            raw_dir=_as_path(str(paths_raw.get("raw_dir", "data/raw")), root),
            chroma_dir=_as_path(str(paths_raw.get("chroma_dir", "data/chroma")), root),
            logs_dir=_as_path(str(paths_raw.get("logs_dir", "data/logs")), root),
        ),
        scrape=ScrapeSettings(
            start_url=str(scrape_raw.get("start_url", "https://neutrotex.com/")),
            allowed_hosts=hosts or ("neutrotex.com", "www.neutrotex.com"),
            sitemap_url=str(scrape_raw.get("sitemap_url", "https://neutrotex.com/sitemap.xml")),
            user_agent=str(scrape_raw.get("user_agent", "NeutrotexLocalAssistant/1.0")),
            request_timeout_seconds=float(scrape_raw.get("request_timeout_seconds", 20)),
            delay_seconds=float(scrape_raw.get("delay_seconds", 1.0)),
            max_pages=int(scrape_raw.get("max_pages", 100)),
            max_response_bytes=int(scrape_raw.get("max_response_bytes", 5_000_000)),
            min_text_chars=int(scrape_raw.get("min_text_chars", 80)),
            playwright_fallback=bool(scrape_raw.get("playwright_fallback", True)),
            playwright_min_text_chars=int(scrape_raw.get("playwright_min_text_chars", 120)),
            include_blog=bool(scrape_raw.get("include_blog", True)),
            include_portfolio=bool(scrape_raw.get("include_portfolio", True)),
            skip_extensions=extensions,
        ),
        chunking=ChunkSettings(
            chunk_size_tokens=int(chunk_raw.get("chunk_size_tokens", 480)),
            chunk_overlap_tokens=int(chunk_raw.get("chunk_overlap_tokens", 50)),
            min_chunk_chars=int(chunk_raw.get("min_chunk_chars", 40)),
        ),
        embeddings=EmbeddingSettings(
            model_name=str(embed_raw.get("model_name", "BAAI/bge-small-en-v1.5")),
            query_prefix=str(embed_raw.get("query_prefix", "")),
            batch_size=int(embed_raw.get("batch_size", 32)),
            normalize=bool(embed_raw.get("normalize", True)),
            device=str(embed_raw.get("device", "auto")),
        ),
        vector_store=VectorStoreSettings(
            collection_name=str(store_raw.get("collection_name", "neutrotex_kb")),
            distance=str(store_raw.get("distance", "cosine")),
        ),
        retrieval=RetrievalSettings(
            top_k=int(retrieval_raw.get("top_k", 5)),
            min_score=float(retrieval_raw.get("min_score", 0.35)),
        ),
        raw=raw,
        project_root=root,
    )


def resolve_device(preference: str) -> str:
    """Pick CUDA when it is available and the config asks for automatic selection."""
    if preference and preference != "auto":
        return preference
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        return "cpu"
    return "cpu"
