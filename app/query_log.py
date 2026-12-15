"""Append question logs with sources, answers, and stage latency."""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import Settings
from app.qa import AnswerResult
from app.retrieve import RetrievedChunk

logger = logging.getLogger(__name__)
_WRITE_LOCK = threading.Lock()


def source_records(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.source in seen:
            continue
        seen.add(chunk.source)
        records.append(
            {
                "title": chunk.title,
                "url": chunk.source,
                "score": round(chunk.score, 4),
            }
        )
    return records


def log_path(settings: Settings) -> Path:
    return settings.paths.logs_dir / settings.logging.filename


def log_query(
    settings: Settings,
    *,
    question: str,
    answer: str,
    sources: list[RetrievedChunk] | list[dict[str, Any]],
    channel: str,
    session_id: str = "",
    transcript: str | None = None,
    used_fallback: bool = False,
    best_score: float = 0.0,
    retrieval_query: str = "",
    latency: dict[str, float | None] | None = None,
) -> None:
    """Write one JSON line for a completed question."""
    if not settings.logging.enabled:
        return
    if sources and isinstance(sources[0], RetrievedChunk):
        source_payload = source_records(sources)  # type: ignore[arg-type]
    else:
        source_payload = list(sources)  # type: ignore[arg-type]
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "channel": channel,
        "session_id": session_id,
        "question": question,
        "transcript": transcript,
        "answer": answer,
        "sources": source_payload,
        "used_fallback": used_fallback,
        "best_score": round(best_score, 4),
        "retrieval_query": retrieval_query,
        "latency": latency or {},
    }
    path = log_path(settings)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False)
        with _WRITE_LOCK:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
    except OSError:
        logger.exception("Could not write the query log")


def log_answer(
    settings: Settings,
    result: AnswerResult,
    *,
    question: str,
    channel: str,
    session_id: str = "",
    transcript: str | None = None,
    latency: dict[str, float | None] | None = None,
) -> None:
    timings = {
        "retrieve_seconds": result.retrieve_seconds,
        "generate_seconds": result.generate_seconds,
        "answer_seconds": result.answer_seconds,
    }
    if latency:
        timings.update(latency)
    log_query(
        settings,
        question=question,
        answer=result.answer,
        sources=result.sources,
        channel=channel,
        session_id=session_id,
        transcript=transcript,
        used_fallback=result.used_fallback,
        best_score=result.best_score,
        retrieval_query=result.retrieval_query,
        latency=timings,
    )
