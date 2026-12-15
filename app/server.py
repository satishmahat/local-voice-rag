"""FastAPI server for text questions, voice questions, health, and reingestion."""

from __future__ import annotations

import base64
import io
import json
import logging
import queue
import tempfile
import threading
import time
import wave
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import Settings, load_settings
from app.ingest import build_knowledge_base
from app.llm import LlmError
from app.qa import Conversation
from app.query_log import log_answer, log_query
from app.retrieve import RetrievedChunk
from app.stt import load_whisper, transcribe_audio
from app.tts import ensure_piper_runtime, ensure_voice, synthesize_sentence

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
STT_LOCK = threading.Lock()
TTS_LOCK = threading.Lock()


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    session_id: str = "default"
    speak: bool = True
    stream: bool = True


class SessionStore:
    """Keep a short conversation history for each browser session."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._sessions: dict[str, Conversation] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def lock_for(self, session_id: str) -> threading.Lock:
        with self._guard:
            if session_id not in self._locks:
                self._locks[session_id] = threading.Lock()
            return self._locks[session_id]

    def conversation(self, session_id: str) -> Conversation:
        with self._guard:
            if session_id not in self._sessions:
                self._sessions[session_id] = Conversation(self.settings)
            return self._sessions[session_id]


def wav_bytes(pcm: bytes, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm)
    return buffer.getvalue()


def unique_sources(chunks: list[RetrievedChunk]) -> list[dict[str, str]]:
    sources: list[dict[str, str]] = []
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.source in seen:
            continue
        seen.add(chunk.source)
        sources.append({"title": chunk.title, "url": chunk.source})
    return sources


def stream_answer(
    conversation: Conversation,
    question: str,
    transcript: str | None = None,
    channel: str = "web-text",
    session_id: str = "",
    stt_seconds: float | None = None,
    started_at: float | None = None,
) -> Iterator[str]:
    """Yield newline-delimited JSON events, including sentence audio as it is ready."""
    settings = conversation.settings
    events: queue.Queue[dict[str, Any] | None] = queue.Queue()
    started = started_at if started_at is not None else time.perf_counter()
    tts_seconds = 0.0
    first_audio_seconds: float | None = None
    if transcript is not None:
        yield json.dumps({"type": "transcript", "text": transcript}) + "\n"

    def on_sentence(sentence: str) -> None:
        nonlocal tts_seconds, first_audio_seconds
        tts_started = time.perf_counter()
        with TTS_LOCK:
            audio = synthesize_sentence(settings, sentence)
        tts_seconds += time.perf_counter() - tts_started
        if not audio.pcm:
            return
        if first_audio_seconds is None:
            first_audio_seconds = round(time.perf_counter() - started, 3)
        events.put(
            {
                "type": "audio",
                "text": audio.text,
                "sample_rate": audio.sample_rate,
                "wav_base64": base64.b64encode(wav_bytes(audio.pcm, audio.sample_rate)).decode("ascii"),
            }
        )

    def worker() -> None:
        try:
            result = conversation.ask(question, on_sentence=on_sentence)
            log_answer(
                settings,
                result,
                question=question,
                channel=channel,
                session_id=session_id,
                transcript=transcript,
                latency={
                    "stt_seconds": stt_seconds,
                    "tts_seconds": round(tts_seconds, 3),
                    "first_audio_seconds": first_audio_seconds,
                    "total_seconds": round(time.perf_counter() - started, 3),
                },
            )
            events.put(
                {
                    "type": "done",
                    "answer": result.answer,
                    "sources": unique_sources(result.sources),
                    "used_fallback": result.used_fallback,
                    "best_score": round(result.best_score, 4),
                }
            )
        except LlmError as exc:
            events.put({"type": "error", "message": str(exc)})
        except Exception as exc:
            logger.exception("Answer generation failed")
            events.put({"type": "error", "message": str(exc)})
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True).start()
    while True:
        item = events.get()
        if item is None:
            break
        yield json.dumps(item) + "\n"


def collect_answer(
    conversation: Conversation,
    question: str,
    speak: bool,
    session_id: str = "",
) -> dict[str, Any]:
    settings = conversation.settings
    audio_parts: list[bytes] = []
    started = time.perf_counter()
    tts_seconds = 0.0
    first_audio_seconds: float | None = None

    def on_sentence(sentence: str) -> None:
        nonlocal tts_seconds, first_audio_seconds
        if not speak:
            return
        tts_started = time.perf_counter()
        with TTS_LOCK:
            audio = synthesize_sentence(settings, sentence)
        tts_seconds += time.perf_counter() - tts_started
        if audio.pcm:
            if first_audio_seconds is None:
                first_audio_seconds = round(time.perf_counter() - started, 3)
            audio_parts.append(wav_bytes(audio.pcm, audio.sample_rate))

    result = conversation.ask(question, on_sentence=on_sentence if speak else None)
    log_answer(
        settings,
        result,
        question=question,
        channel="web-text",
        session_id=session_id,
        latency={
            "stt_seconds": None,
            "tts_seconds": round(tts_seconds, 3) if speak else None,
            "first_audio_seconds": first_audio_seconds,
            "total_seconds": round(time.perf_counter() - started, 3),
        },
    )
    payload: dict[str, Any] = {
        "answer": result.answer,
        "sources": unique_sources(result.sources),
        "used_fallback": result.used_fallback,
        "best_score": round(result.best_score, 4),
    }
    if speak:
        payload["audio"] = [base64.b64encode(part).decode("ascii") for part in audio_parts]
    return payload


def ollama_available(settings: Settings) -> bool:
    try:
        response = requests.get(f"{settings.llm.base_url}/api/tags", timeout=2)
        return response.ok
    except requests.RequestException:
        return False


def knowledge_base_ready(settings: Settings) -> bool:
    return (settings.paths.chroma_dir / "manifest.json").exists()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    sessions = SessionStore(settings)
    reingest_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if settings.server.warm_models:
            def warm() -> None:
                try:
                    ensure_piper_runtime(settings)
                    ensure_voice(settings)
                    load_whisper(settings)
                    logger.info("Speech models are ready")
                except Exception:
                    logger.exception("Could not warm speech models")

            threading.Thread(target=warm, daemon=True).start()
        yield

    app = FastAPI(title="Local company assistant", lifespan=lifespan)
    origins = list(settings.server.cors_origins) or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=settings.server.cors_allow_credentials and origins != ["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/config")
    def public_config() -> dict[str, str]:
        return {
            "name": settings.company.name,
            "contact": settings.company.fallback_contact or settings.company.contact_email,
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        ready = knowledge_base_ready(settings)
        return {
            "status": "ok" if ready else "missing_knowledge_base",
            "knowledge_base": ready,
            "ollama": ollama_available(settings),
            "model": settings.llm.model,
        }

    @app.post("/ask")
    def ask(payload: AskRequest) -> Any:
        if not knowledge_base_ready(settings):
            raise HTTPException(status_code=503, detail="Knowledge base is missing. Run ingest first.")
        session_id = payload.session_id.strip() or "default"
        conversation = sessions.conversation(session_id)
        lock = sessions.lock_for(session_id)
        if payload.stream and payload.speak:
            def generate() -> Iterator[str]:
                with lock:
                    yield from stream_answer(
                        conversation,
                        payload.question,
                        channel="web-text",
                        session_id=session_id,
                    )

            return StreamingResponse(generate(), media_type="application/x-ndjson")
        with lock:
            try:
                return collect_answer(
                    conversation,
                    payload.question,
                    speak=payload.speak,
                    session_id=session_id,
                )
            except LlmError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/ask-voice")
    async def ask_voice(
        audio: UploadFile = File(...),
        session_id: str = Form("default"),
    ) -> StreamingResponse:
        if not knowledge_base_ready(settings):
            raise HTTPException(status_code=503, detail="Knowledge base is missing. Run ingest first.")
        data = await audio.read()
        if not data:
            raise HTTPException(status_code=400, detail="The audio upload was empty.")
        if len(data) > settings.server.max_upload_bytes:
            raise HTTPException(status_code=413, detail="The audio upload is too large.")

        suffix = Path(audio.filename or "question.webm").suffix or ".webm"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            handle.write(data)
            temp_path = Path(handle.name)

        session_key = session_id.strip() or "default"
        conversation = sessions.conversation(session_key)
        lock = sessions.lock_for(session_key)

        def generate() -> Iterator[str]:
            try:
                started = time.perf_counter()
                with STT_LOCK:
                    transcript = transcribe_audio(settings, temp_path)
                stt_seconds = round(time.perf_counter() - started, 3)
                logger.info("Transcribed voice question in %.2fs", stt_seconds)
                if not transcript:
                    message = "I did not catch that. Please try again."
                    log_query(
                        settings,
                        question="",
                        answer=message,
                        sources=[],
                        channel="web-voice",
                        session_id=session_key,
                        transcript="",
                        used_fallback=True,
                        latency={
                            "stt_seconds": stt_seconds,
                            "total_seconds": round(time.perf_counter() - started, 3),
                        },
                    )
                    yield json.dumps({"type": "transcript", "text": ""}) + "\n"
                    yield json.dumps({"type": "done", "answer": message, "sources": [], "used_fallback": True}) + "\n"
                    return
                with lock:
                    yield from stream_answer(
                        conversation,
                        transcript,
                        transcript=transcript,
                        channel="web-voice",
                        session_id=session_key,
                        stt_seconds=stt_seconds,
                        started_at=started,
                    )
            except Exception as exc:
                logger.exception("Voice question failed")
                yield json.dumps({"type": "error", "message": str(exc)}) + "\n"
            finally:
                temp_path.unlink(missing_ok=True)

        return StreamingResponse(generate(), media_type="application/x-ndjson")

    @app.post("/reingest")
    def reingest(from_cache: bool = False) -> dict[str, Any]:
        if not reingest_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="A knowledge-base rebuild is already running.")
        try:
            stats = build_knowledge_base(settings, from_cache=from_cache)
            return {"status": "ok", **stats}
        except Exception as exc:
            logger.exception("Reingest failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            reingest_lock.release()

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app


app = create_app()


def main() -> None:
    import uvicorn

    settings = load_settings()
    uvicorn.run(
        "app.server:app",
        host=settings.server.host,
        port=settings.server.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
