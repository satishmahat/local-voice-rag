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
    followup_context_turns: int


@dataclass(frozen=True)
class LlmSettings:
    provider: str
    base_url: str
    model: str
    temperature: float
    max_tokens: int
    stream: bool
    memory_turns: int
    timeout_seconds: float
    keep_alive: str


@dataclass(frozen=True)
class SttSettings:
    model_name: str
    compute_type_cpu: str
    compute_type_cuda: str
    device: str
    language: str
    vad_filter: bool
    beam_size: int
    vad_min_silence_ms: int
    download_dir: Path
    sample_rate: int
    max_record_seconds: int


@dataclass(frozen=True)
class TtsSettings:
    voice: str
    voice_dir: Path
    runtime_dir: Path
    sample_rate: int
    length_scale: float
    sentence_silence_ms: int
    piper_release: str


@dataclass(frozen=True)
class LoggingSettings:
    enabled: bool
    filename: str


@dataclass(frozen=True)
class EvaluationSettings:
    questions_file: str


@dataclass(frozen=True)
class ServerSettings:
    host: str
    port: int
    cors_origins: tuple[str, ...]
    cors_allow_credentials: bool
    max_upload_bytes: int
    warm_models: bool


@dataclass(frozen=True)
class Settings:
    company: CompanySettings
    paths: PathSettings
    scrape: ScrapeSettings
    chunking: ChunkSettings
    embeddings: EmbeddingSettings
    vector_store: VectorStoreSettings
    retrieval: RetrievalSettings
    llm: LlmSettings
    stt: SttSettings
    tts: TtsSettings
    server: ServerSettings
    logging: LoggingSettings
    evaluation: EvaluationSettings
    raw: dict[str, Any]
    project_root: Path


def _as_path(value: str, root: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (root / path).resolve()


def load_settings(config_path: Path | None = None, use_workspace: bool = True) -> Settings:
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
    llm_raw = raw.get("llm", {})
    stt_raw = raw.get("stt", {})
    tts_raw = raw.get("tts", {})
    server_raw = raw.get("server", {})
    logging_raw = raw.get("logging", {})
    evaluation_raw = raw.get("evaluation", {})

    phones = tuple(str(item) for item in company_raw.get("contact_phones", []))
    hosts = tuple(str(item).lower() for item in scrape_raw.get("allowed_hosts", []))
    extensions = tuple(str(item).lower() for item in scrape_raw.get("skip_extensions", []))

    settings = Settings(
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
            top_k=int(retrieval_raw.get("top_k", 4)),
            min_score=float(retrieval_raw.get("min_score", 0.55)),
            followup_context_turns=int(retrieval_raw.get("followup_context_turns", 2)),
        ),
        llm=LlmSettings(
            provider=str(llm_raw.get("provider", "ollama")),
            base_url=str(llm_raw.get("base_url", "http://127.0.0.1:11434")).rstrip("/"),
            model=str(llm_raw.get("model", "qwen2.5:3b-instruct")),
            temperature=float(llm_raw.get("temperature", 0.2)),
            max_tokens=int(llm_raw.get("max_tokens", 220)),
            stream=bool(llm_raw.get("stream", True)),
            memory_turns=int(llm_raw.get("memory_turns", 4)),
            timeout_seconds=float(llm_raw.get("timeout_seconds", 120)),
            keep_alive=str(llm_raw.get("keep_alive", "10m")),
        ),
        stt=SttSettings(
            model_name=str(stt_raw.get("model_name", "small.en")),
            compute_type_cpu=str(stt_raw.get("compute_type_cpu", "int8")),
            compute_type_cuda=str(stt_raw.get("compute_type_cuda", "float16")),
            device=str(stt_raw.get("device", "auto")),
            language=str(stt_raw.get("language", "en")),
            vad_filter=bool(stt_raw.get("vad_filter", True)),
            beam_size=int(stt_raw.get("beam_size", 1)),
            vad_min_silence_ms=int(stt_raw.get("vad_min_silence_ms", 400)),
            download_dir=_as_path(str(stt_raw.get("download_dir", "models/whisper")), root),
            sample_rate=int(stt_raw.get("sample_rate", 16000)),
            max_record_seconds=int(stt_raw.get("max_record_seconds", 20)),
        ),
        tts=TtsSettings(
            voice=str(tts_raw.get("voice", "en_US-ljspeech-medium")),
            voice_dir=_as_path(str(tts_raw.get("voice_dir", "models/piper")), root),
            runtime_dir=_as_path(str(tts_raw.get("runtime_dir", "models/piper/runtime")), root),
            sample_rate=int(tts_raw.get("sample_rate", 22050)),
            length_scale=float(tts_raw.get("length_scale", 1.0)),
            sentence_silence_ms=int(tts_raw.get("sentence_silence_ms", 180)),
            piper_release=str(tts_raw.get("piper_release", "2023.11.14-2")),
        ),
        logging=LoggingSettings(
            enabled=bool(logging_raw.get("enabled", True)),
            filename=str(logging_raw.get("filename", "queries.jsonl")),
        ),
        evaluation=EvaluationSettings(
            questions_file=str(evaluation_raw.get("questions_file", "eval/questions.yaml")),
        ),
        server=ServerSettings(
            host=str(server_raw.get("host", "127.0.0.1")),
            port=int(server_raw.get("port", 8000)),
            cors_origins=tuple(str(item) for item in server_raw.get("cors_origins", ["*"])),
            cors_allow_credentials=bool(server_raw.get("cors_allow_credentials", False)),
            max_upload_bytes=int(server_raw.get("max_upload_bytes", 15_000_000)),
            warm_models=bool(server_raw.get("warm_models", True)),
        ),
        raw=raw,
        project_root=root,
    )
    if use_workspace:
        from app.workspace import apply_workspace

        return apply_workspace(settings)
    return settings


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
