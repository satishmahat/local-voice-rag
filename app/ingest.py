"""Build the local knowledge base from the website and extra source files."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable
from typing import Any, Iterable, Protocol

from app.config import Settings, load_settings
from app.embeddings import load_embedding_model
from app.scrape import PageDocument, crawl_site

logger = logging.getLogger(__name__)

EXTRA_SUFFIXES = {".txt", ".md", ".pdf"}


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ...

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        ...


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    title: str
    source_type: str
    chunk_index: int


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def token_length(tokenizer: TokenizerLike, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def split_units(text: str) -> list[str]:
    """Split text into paragraphs and sentences so chunks stay readable."""
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if not paragraph:
            continue
        pieces = re.split(r"(?<=[.!?])\s+", paragraph)
        units.extend(piece.strip() for piece in pieces if piece.strip())
    return units


def split_long_unit(tokenizer: TokenizerLike, text: str, chunk_size: int, overlap: int) -> list[str]:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= chunk_size:
        return [text]
    step = max(chunk_size - overlap, 1)
    parts: list[str] = []
    start = 0
    while start < len(token_ids):
        window = token_ids[start : start + chunk_size]
        decoded = tokenizer.decode(window, skip_special_tokens=True).strip()
        if decoded:
            parts.append(decoded)
        if start + chunk_size >= len(token_ids):
            break
        start += step
    return parts


def chunk_text(
    text: str,
    tokenizer: TokenizerLike,
    chunk_size: int,
    overlap: int,
    min_chars: int,
) -> list[str]:
    """Pack sentences into chunks of about chunk_size tokens with token overlap."""
    units: list[str] = []
    for unit in split_units(text):
        if token_length(tokenizer, unit) > chunk_size:
            units.extend(split_long_unit(tokenizer, unit, chunk_size, overlap))
        else:
            units.append(unit)

    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    def emit() -> None:
        if not current:
            return
        joined = " ".join(current).strip()
        if len(joined) >= min_chars:
            chunks.append(joined)

    for unit in units:
        unit_tokens = token_length(tokenizer, unit)
        if current and current_tokens + unit_tokens > chunk_size:
            emit()
            overlap_units: list[str] = []
            overlap_tokens = 0
            for previous in reversed(current):
                previous_tokens = token_length(tokenizer, previous)
                if overlap_units and overlap_tokens + previous_tokens > overlap:
                    break
                overlap_units.append(previous)
                overlap_tokens += previous_tokens
                if overlap_tokens >= overlap:
                    break
            current = list(reversed(overlap_units))
            current_tokens = overlap_tokens
            if current and current_tokens + unit_tokens > chunk_size:
                current = []
                current_tokens = 0
        current.append(unit)
        current_tokens += unit_tokens
    emit()
    return chunks


def clean_markdown(text: str) -> str:
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[*_`]+", "", text)
    return text.strip()


def title_from_text(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip().lstrip("#").strip()
        if stripped:
            return stripped[:160]
    return fallback


def read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        extracted = page.extract_text() or ""
        if extracted.strip():
            pages.append(extracted.strip())
    return "\n\n".join(pages).strip()


def load_extra_sources(settings: Settings) -> list[PageDocument]:
    """Load .txt, .md, and .pdf files dropped into the extra sources folder."""
    extra_dir = settings.paths.extra_dir
    extra_dir.mkdir(parents=True, exist_ok=True)
    documents: list[PageDocument] = []
    files = sorted(
        path
        for path in extra_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in EXTRA_SUFFIXES and not path.name.startswith(".")
    )
    for path in files:
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                text = read_pdf(path)
            else:
                try:
                    text = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    text = path.read_text(encoding="latin-1")
                if suffix == ".md":
                    title = title_from_text(text, path.stem)
                    text = clean_markdown(text)
                else:
                    title = title_from_text(text, path.stem)
            if suffix == ".pdf":
                title = path.stem.replace("_", " ").replace("-", " ")
        except Exception as exc:
            logger.warning("Could not read extra source %s: %s", path, exc)
            continue
        text = text.strip()
        if len(text) < settings.scrape.min_text_chars:
            logger.info("Skipping extra source %s because it is too short", path)
            continue
        relative = path.relative_to(settings.project_root).as_posix()
        documents.append(
            PageDocument(
                source=relative,
                title=title if suffix != ".pdf" else path.stem.replace("_", " ").replace("-", " "),
                text=text,
                source_type="extra",
            )
        )
        logger.info("Loaded extra source %s", relative)
    return documents


def save_raw_documents(settings: Settings, documents: Iterable[PageDocument]) -> None:
    settings.paths.raw_dir.mkdir(parents=True, exist_ok=True)
    target = settings.paths.raw_dir / "pages.jsonl"
    with target.open("w", encoding="utf-8") as handle:
        for document in documents:
            handle.write(json.dumps(document.to_dict(), ensure_ascii=False) + "\n")


def load_raw_documents(settings: Settings) -> list[PageDocument]:
    target = settings.paths.raw_dir / "pages.jsonl"
    if not target.exists():
        raise FileNotFoundError(f"No cached crawl found at {target}. Run ingest without --from-cache first.")
    documents: list[PageDocument] = []
    with target.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            documents.append(
                PageDocument(
                    source=str(payload["source"]),
                    title=str(payload["title"]),
                    text=str(payload["text"]),
                    source_type=str(payload.get("source_type", "website")),
                )
            )
    return documents


def make_chunk_id(source: str, chunk_index: int, text: str) -> str:
    digest = hashlib.sha256(f"{source}|{chunk_index}|{text}".encode("utf-8")).hexdigest()
    return digest


def build_chunks(documents: list[PageDocument], tokenizer: TokenizerLike, settings: Settings) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen_ids: set[str] = set()
    for document in documents:
        body = document.text.strip()
        titled = f"{document.title}. {body}" if document.title else body
        pieces = chunk_text(
            titled,
            tokenizer,
            settings.chunking.chunk_size_tokens,
            settings.chunking.chunk_overlap_tokens,
            settings.chunking.min_chunk_chars,
        )
        for index, piece in enumerate(pieces):
            chunk_id = make_chunk_id(document.source, index, piece)
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=piece,
                    source=document.source,
                    title=document.title,
                    source_type=document.source_type,
                    chunk_index=index,
                )
            )
    return chunks


def embed_texts(model: Any, texts: list[str], settings: Settings) -> list[list[float]]:
    vectors = model.encode(
        texts,
        batch_size=settings.embeddings.batch_size,
        normalize_embeddings=settings.embeddings.normalize,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return [vector.astype(float).tolist() for vector in vectors]


def replace_collection(settings: Settings, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
    """Replace the persistent collection so a rebuild cannot leave duplicate chunks."""
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    settings.paths.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(settings.paths.chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    name = settings.vector_store.collection_name
    existing = {collection.name for collection in client.list_collections()}
    if name in existing:
        client.delete_collection(name)
    collection = client.create_collection(
        name=name,
        metadata={"hnsw:space": settings.vector_store.distance},
    )
    batch_size = 100
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.add(
            ids=[chunk.chunk_id for chunk in batch],
            documents=[chunk.text for chunk in batch],
            embeddings=embeddings[start : start + batch_size],
            metadatas=[
                {
                    "source": chunk.source,
                    "title": chunk.title,
                    "source_type": chunk.source_type,
                    "chunk_index": chunk.chunk_index,
                }
                for chunk in batch
            ],
        )

    manifest = {
        "collection": name,
        "chunk_count": len(chunks),
        "sources": sorted({chunk.source for chunk in chunks}),
        "embedding_model": settings.embeddings.model_name,
    }
    (settings.paths.chroma_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def save_chunk_preview(settings: Settings, chunks: list[Chunk]) -> None:
    settings.paths.raw_dir.mkdir(parents=True, exist_ok=True)
    target = settings.paths.raw_dir / "chunks.jsonl"
    with target.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(
                json.dumps(
                    {
                        "id": chunk.chunk_id,
                        "source": chunk.source,
                        "title": chunk.title,
                        "source_type": chunk.source_type,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def build_knowledge_base(
    settings: Settings,
    from_cache: bool = False,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, int]:
    def report(stage: str, message: str, **extra: Any) -> None:
        if on_progress:
            payload = {"stage": stage, "message": message}
            payload.update(extra)
            on_progress(payload)

    if from_cache:
        report("cache", "Loading the last saved website pages.")
        pages = load_raw_documents(settings)
        logger.info("Loaded %s cached website documents", len(pages))
    else:
        report("crawl", "Starting the website crawl.", fetched=0, extracted=0, max_pages=settings.scrape.max_pages)
        pages = crawl_site(settings, on_progress=on_progress)
        if not pages:
            raise RuntimeError("Crawl produced no documents. The existing knowledge base was left unchanged.")
        save_raw_documents(settings, pages)

    report("extras", "Adding extra source files.", pages=len(pages))
    extras = load_extra_sources(settings)
    documents = pages + extras
    report("embed", "Building the knowledge base.", pages=len(pages), extra_files=len(extras))
    model = load_embedding_model(settings)
    chunks = build_chunks(documents, model.tokenizer, settings)
    if not chunks:
        raise RuntimeError("No chunks were produced. The existing knowledge base was left unchanged.")

    embeddings = embed_texts(model, [chunk.text for chunk in chunks], settings)
    report("store", "Saving the knowledge base.", chunks=len(chunks))
    replace_collection(settings, chunks, embeddings)
    save_chunk_preview(settings, chunks)
    stats = {
        "pages": len(pages),
        "extra_files": len(extras),
        "chunks": len(chunks),
    }
    logger.info(
        "Knowledge base ready: %s pages, %s extra files, %s chunks",
        stats["pages"],
        stats["extra_files"],
        stats["chunks"],
    )
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crawl sources and rebuild the local knowledge base.")
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="Rebuild from the last saved crawl plus current files in data/extra.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional path to config.yaml.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_stdout()
    configure_logging()
    args = parse_args(argv)
    settings = load_settings(args.config)
    stats = build_knowledge_base(settings, from_cache=args.from_cache)
    print(
        f"Indexed {stats['chunks']} chunks from {stats['pages']} pages "
        f"and {stats['extra_files']} extra files."
    )
    print(f"Vector store: {settings.paths.chroma_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
