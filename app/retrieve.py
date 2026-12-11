"""Retrieve the most relevant knowledge-base chunks for a query."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from typing import Any

from app.config import Settings, load_settings
from app.embeddings import load_embedding_model

logger = logging.getLogger(__name__)

_MODEL: Any = None
_MODEL_NAME: str | None = None


@dataclass
class RetrievedChunk:
    text: str
    source: str
    title: str
    source_type: str
    chunk_index: int
    score: float


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def get_model(settings: Settings) -> Any:
    global _MODEL, _MODEL_NAME
    if _MODEL is None or _MODEL_NAME != settings.embeddings.model_name:
        _MODEL = load_embedding_model(settings)
        _MODEL_NAME = settings.embeddings.model_name
    return _MODEL


def open_collection(settings: Settings) -> Any:
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    if not settings.paths.chroma_dir.exists():
        raise FileNotFoundError("Knowledge base not found. Run: python -m app.ingest")
    client = chromadb.PersistentClient(
        path=str(settings.paths.chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    try:
        return client.get_collection(settings.vector_store.collection_name)
    except Exception as exc:
        raise FileNotFoundError("Knowledge base collection is missing. Run: python -m app.ingest") from exc


def embed_query(settings: Settings, query: str) -> list[float]:
    model = get_model(settings)
    prefixed = f"{settings.embeddings.query_prefix}{query}" if settings.embeddings.query_prefix else query
    vector = model.encode(
        [prefixed],
        normalize_embeddings=settings.embeddings.normalize,
        convert_to_numpy=True,
    )[0]
    return vector.astype(float).tolist()


def retrieve(query: str, settings: Settings | None = None, top_k: int | None = None) -> list[RetrievedChunk]:
    """Return the top matching chunks, with cosine similarity as the score."""
    settings = settings or load_settings()
    collection = open_collection(settings)
    limit = top_k or settings.retrieval.top_k
    if collection.count() == 0:
        return []
    result = collection.query(
        query_embeddings=[embed_query(settings, query)],
        n_results=min(limit, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    matches: list[RetrievedChunk] = []
    for document, metadata, distance in zip(documents, metadatas, distances):
        metadata = metadata or {}
        # Chroma cosine distance is 1 - cosine similarity for normalized vectors.
        score = 1.0 - float(distance)
        matches.append(
            RetrievedChunk(
                text=str(document),
                source=str(metadata.get("source", "")),
                title=str(metadata.get("title", "")),
                source_type=str(metadata.get("source_type", "")),
                chunk_index=int(metadata.get("chunk_index", 0)),
                score=score,
            )
        )
    return matches


def format_matches(query: str, matches: list[RetrievedChunk]) -> str:
    lines = [f"Query: {query}", f"Matches: {len(matches)}", ""]
    for rank, match in enumerate(matches, start=1):
        lines.append(f"[{rank}] score={match.score:.4f}")
        lines.append(f"    title: {match.title}")
        lines.append(f"    source: {match.source}")
        lines.append(f"    chunk: {match.chunk_index}")
        lines.append(f"    text: {match.text}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print the top knowledge-base chunks for a test query.")
    parser.add_argument("query", nargs="*", help="Question to search for.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to print.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_stdout()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    query = " ".join(args.query).strip() or "What services does Neutrotex offer?"
    settings = load_settings()
    matches = retrieve(query, settings=settings, top_k=args.top_k)
    print(format_matches(query, matches), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
