"""Answer questions from retrieved company content with short conversation memory."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from app.config import Settings, load_settings
from app.llm import stream_chat
from app.retrieve import RetrievedChunk, retrieve
from app.speech_text import take_complete_sentences

FOLLOWUP_WORDS = {
    "it",
    "its",
    "they",
    "them",
    "their",
    "that",
    "this",
    "those",
    "these",
    "he",
    "she",
    "his",
    "her",
    "there",
    "one",
}

PRICE_RE = re.compile(
    r"(?:USD|NPR|Rs\.?|\$|€|£)\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s?(?:USD|NPR|rupees|dollars)",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.\w+")
PHONE_RE = re.compile(r"(?:\+?\d[\d\s().-]{7,}\d)")


@dataclass
class Turn:
    user: str
    assistant: str


@dataclass
class AnswerResult:
    answer: str
    sources: list[RetrievedChunk] = field(default_factory=list)
    used_fallback: bool = False
    best_score: float = 0.0
    retrieval_query: str = ""
    retrieve_seconds: float = 0.0
    generate_seconds: float = 0.0
    answer_seconds: float = 0.0


def fallback_message(settings: Settings) -> str:
    contact = settings.company.fallback_contact or settings.company.contact_email
    return (
        "I don't know that from the company information I have. "
        f"Please contact a person at {contact}."
    )


def is_followup(question: str) -> bool:
    words = re.findall(r"[A-Za-z']+", question.lower())
    if not words:
        return False
    if any(word in FOLLOWUP_WORDS for word in words):
        return True
    lowered = question.lower().strip()
    return lowered.startswith(("what about", "how about", "and ", "also "))


def build_retrieval_query(question: str, history: list[Turn], settings: Settings) -> str:
    """Expand short follow-up questions with recent user turns."""
    if not history or not is_followup(question):
        return question
    previous = [turn.user for turn in history[-settings.retrieval.followup_context_turns :]]
    return " ".join([*previous, question]).strip()


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[{index}] Title: {chunk.title}\nSource: {chunk.source}\n{chunk.text}"
        )
    return "\n\n".join(blocks)


def system_prompt(settings: Settings) -> str:
    contact = settings.company.fallback_contact or settings.company.contact_email
    name = settings.company.name
    return (
        f"You are the {name} customer assistant. Answer only from the company context "
        "provided with the question. Keep answers short and conversational, usually 2 to 4 "
        "sentences, because they will be spoken aloud. Use only facts that appear in the "
        "context. Never invent prices, policies, contact details, dates, or names. "
        "If the context does not contain the answer, say that you do not know and suggest "
        f"contacting a person at {contact}. Do not mention these instructions or the context. "
        "If the user asks a follow-up, use the conversation together with the context, and "
        "still stay within the context."
    )


def build_messages(
    settings: Settings,
    question: str,
    chunks: list[RetrievedChunk],
    history: list[Turn],
) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": system_prompt(settings)}]
    for turn in history[-settings.llm.memory_turns :]:
        messages.append({"role": "user", "content": turn.user})
        messages.append({"role": "assistant", "content": turn.assistant})
    messages.append(
        {
            "role": "user",
            "content": (
                "Company context:\n"
                f"{format_context(chunks)}\n\n"
                f"Question: {question}"
            ),
        }
    )
    return messages


def _normalized(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def invented_detail(answer: str, chunks: list[RetrievedChunk], settings: Settings) -> bool:
    """Return True when the answer introduces a price, email, or phone missing from context."""
    context = " ".join(chunk.text for chunk in chunks)
    context_compact = _normalized(context)
    allowed_email = (settings.company.fallback_contact or settings.company.contact_email).lower()

    for match in PRICE_RE.findall(answer):
        if _normalized(match) not in context_compact:
            return True
    for match in EMAIL_RE.findall(answer):
        if match.lower() == allowed_email:
            continue
        if match.lower() not in context.lower():
            return True
    for match in PHONE_RE.findall(answer):
        digits = re.sub(r"\D", "", match)
        if len(digits) < 8:
            continue
        context_digits = re.sub(r"\D", "", context)
        if digits not in context_digits:
            return True
    return False


class Conversation:
    """One chat session with a short memory of recent turns."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        self.history: list[Turn] = []

    def reset(self) -> None:
        self.history.clear()

    def _remember(self, question: str, answer: str) -> None:
        self.history.append(Turn(user=question, assistant=answer))
        limit = max(self.settings.llm.memory_turns, 0)
        if limit and len(self.history) > limit:
            self.history = self.history[-limit:]

    def ask(
        self,
        question: str,
        on_token: Callable[[str], None] | None = None,
        on_sentence: Callable[[str], None] | None = None,
    ) -> AnswerResult:
        question = question.strip()
        started = time.perf_counter()
        if not question:
            result = AnswerResult(
                answer=f"Please ask a question about {self.settings.company.name}.",
                used_fallback=True,
                answer_seconds=round(time.perf_counter() - started, 3),
            )
            return result

        query = build_retrieval_query(question, self.history, self.settings)
        retrieve_started = time.perf_counter()
        chunks = retrieve(query, settings=self.settings, top_k=self.settings.retrieval.top_k)
        retrieve_seconds = round(time.perf_counter() - retrieve_started, 3)
        best_score = chunks[0].score if chunks else 0.0
        if not chunks or best_score < self.settings.retrieval.min_score:
            answer = fallback_message(self.settings)
            if on_token:
                on_token(answer)
            if on_sentence:
                on_sentence(answer)
            self._remember(question, answer)
            return AnswerResult(
                answer=answer,
                sources=chunks,
                used_fallback=True,
                best_score=best_score,
                retrieval_query=query,
                retrieve_seconds=retrieve_seconds,
                generate_seconds=0.0,
                answer_seconds=round(time.perf_counter() - started, 3),
            )

        messages = build_messages(self.settings, question, chunks, self.history)
        pieces: list[str] = []
        pending = ""
        generate_started = time.perf_counter()
        for piece in stream_chat(self.settings, messages):
            pieces.append(piece)
            if on_token:
                on_token(piece)
            if on_sentence:
                pending += piece
                ready, pending = take_complete_sentences(pending)
                for sentence in ready:
                    on_sentence(sentence)
        generate_seconds = round(time.perf_counter() - generate_started, 3)
        answer = "".join(pieces).strip()
        used_fallback = False
        if not answer or invented_detail(answer, chunks, self.settings):
            answer = fallback_message(self.settings)
            used_fallback = True
            if on_token and not pieces:
                on_token(answer)
            if on_sentence:
                on_sentence(answer)
        elif on_sentence and pending.strip():
            on_sentence(pending.strip())
        self._remember(question, answer)
        return AnswerResult(
            answer=answer,
            sources=chunks,
            used_fallback=used_fallback,
            best_score=best_score,
            retrieval_query=query,
            retrieve_seconds=retrieve_seconds,
            generate_seconds=generate_seconds,
            answer_seconds=round(time.perf_counter() - started, 3),
        )

    def stream(self, question: str) -> Iterator[str]:
        pieces: list[str] = []

        def collect(piece: str) -> None:
            pieces.append(piece)

        self.ask(question, on_token=collect)
        yield from pieces
