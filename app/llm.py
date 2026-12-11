"""Call the local Ollama chat API and stream generated tokens."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import requests

from app.config import Settings


class LlmError(RuntimeError):
    """Raised when the local language model cannot produce an answer."""


def _endpoint(settings: Settings) -> str:
    return f"{settings.llm.base_url}/api/chat"


def stream_chat(settings: Settings, messages: list[dict[str, str]]) -> Iterator[str]:
    """Yield response text pieces from Ollama as they are generated."""
    payload: dict[str, Any] = {
        "model": settings.llm.model,
        "messages": messages,
        "stream": settings.llm.stream,
        "keep_alive": settings.llm.keep_alive,
        "options": {
            "temperature": settings.llm.temperature,
            "num_predict": settings.llm.max_tokens,
        },
    }
    try:
        response = requests.post(
            _endpoint(settings),
            json=payload,
            stream=settings.llm.stream,
            timeout=settings.llm.timeout_seconds,
        )
    except requests.RequestException as exc:
        raise LlmError(
            "Could not reach Ollama at "
            f"{settings.llm.base_url}. Start Ollama and pull {settings.llm.model}."
        ) from exc

    if response.status_code == 404:
        raise LlmError(
            f"Ollama does not have model {settings.llm.model}. "
            f"Run: ollama pull {settings.llm.model}"
        )
    try:
        response.raise_for_status()
    except requests.RequestException as exc:
        raise LlmError(f"Ollama request failed with HTTP {response.status_code}.") from exc

    if not settings.llm.stream:
        data = response.json()
        content = str((data.get("message") or {}).get("content") or "")
        if content:
            yield content
        return

    for line in response.iter_lines(decode_unicode=True):
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("error"):
            raise LlmError(str(event["error"]))
        piece = str((event.get("message") or {}).get("content") or "")
        if piece:
            yield piece
        if event.get("done"):
            break


def complete_chat(settings: Settings, messages: list[dict[str, str]]) -> str:
    """Return the full model reply."""
    return "".join(stream_chat(settings, messages)).strip()
