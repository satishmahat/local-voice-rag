"""Clean assistant text and split it into sentences for speech synthesis."""

from __future__ import annotations

import re

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+\b")
MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
SENTENCE_RE = re.compile(r"(.+?[.!?])(?:\s+|$)")


def speak_email(match: re.Match[str]) -> str:
    local, _, domain = match.group(0).partition("@")
    spoken_domain = domain.replace(".", " dot ")
    return f"{local} at {spoken_domain}"


def clean_for_speech(text: str) -> str:
    """Remove markup, URLs, and symbols that sound unnatural when spoken."""
    cleaned = text.replace("\u00a0", " ")
    cleaned = MARKDOWN_LINK_RE.sub(r"\1", cleaned)
    cleaned = URL_RE.sub(" the website ", cleaned)
    cleaned = EMAIL_RE.sub(speak_email, cleaned)
    cleaned = cleaned.replace("+", " plus ")
    cleaned = re.sub(r"[*_`#>|~^]+", " ", cleaned)
    cleaned = re.sub(r"[\[\]{}<>\\]", " ", cleaned)
    cleaned = cleaned.replace("&", " and ")
    cleaned = cleaned.replace("/", " ")
    cleaned = re.sub(r"[•·▪►]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, keeping a trailing fragment if it has no end mark."""
    remaining = text.strip()
    if not remaining:
        return []
    sentences: list[str] = []
    while remaining:
        match = SENTENCE_RE.match(remaining)
        if not match:
            sentences.append(remaining.strip())
            break
        sentence = match.group(1).strip()
        if sentence:
            sentences.append(sentence)
        remaining = remaining[match.end() :].strip()
    return sentences


def take_complete_sentences(buffer: str) -> tuple[list[str], str]:
    """Return finished sentences from a streaming buffer and the unfinished remainder."""
    sentences: list[str] = []
    start = 0
    index = 0
    while index < len(buffer):
        char = buffer[index]
        if char not in ".!?":
            index += 1
            continue
        next_index = index + 1
        if char == "." and next_index < len(buffer) and buffer[next_index].isdigit():
            index += 1
            continue
        if next_index >= len(buffer):
            break
        if not buffer[next_index].isspace() and buffer[next_index] not in "\"'”’":
            index += 1
            continue
        sentence = buffer[start : next_index].strip()
        if sentence:
            sentences.append(sentence)
        index = next_index
        while index < len(buffer) and buffer[index].isspace():
            index += 1
        start = index
    return sentences, buffer[start:]
