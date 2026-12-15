"""Voice question answering: transcribe, answer, and speak sentence by sentence."""

from __future__ import annotations

import argparse
import sys
import time
import wave
from pathlib import Path

import numpy as np

from app.config import Settings, load_settings
from app.llm import LlmError
from app.qa import Conversation, fallback_message
from app.query_log import log_answer
from app.stt import record_microphone, transcribe_audio
from app.tts import SpokenAudio, ensure_piper_runtime, ensure_voice, play_pcm, silence_bytes, synthesize_sentence, write_wav


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def write_question_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def answer_with_voice(
    conversation: Conversation,
    question: str,
    output_path: Path,
    play: bool,
) -> dict[str, object]:
    """Answer a text question and synthesize speech as sentences arrive."""
    settings = conversation.settings
    ensure_piper_runtime(settings)
    ensure_voice(settings)
    chunks: list[SpokenAudio] = []
    first_audio_at: float | None = None
    started = time.perf_counter()

    def on_sentence(sentence: str) -> None:
        nonlocal first_audio_at
        audio = synthesize_sentence(settings, sentence)
        if not audio.pcm:
            return
        if first_audio_at is None:
            first_audio_at = time.perf_counter()
            print(f"First audio ready in {first_audio_at - started:.2f}s")
        chunks.append(audio)
        print(f"Speaking: {audio.text}")
        if play:
            try:
                play_pcm(audio.pcm, audio.sample_rate)
                pause = silence_bytes(settings, audio.sample_rate)
                if pause:
                    play_pcm(pause, audio.sample_rate)
            except Exception as exc:
                print(f"Playback skipped: {exc}")

    print("Assistant: ", end="", flush=True)

    def on_token(piece: str) -> None:
        print(piece, end="", flush=True)

    result = conversation.ask(question, on_token=on_token, on_sentence=on_sentence)
    print()
    if result.sources:
        print("Sources:")
        seen: set[str] = set()
        for chunk in result.sources:
            if chunk.source in seen:
                continue
            seen.add(chunk.source)
            print(f"  - {chunk.source}")
    write_wav(output_path, chunks, settings)
    first_audio = None if first_audio_at is None else round(first_audio_at - started, 3)
    log_answer(
        settings,
        result,
        question=question,
        channel="voice",
        latency={
            "first_audio_seconds": first_audio,
            "total_seconds": round(time.perf_counter() - started, 3),
        },
    )
    return {
        "question": question,
        "answer": result.answer,
        "sources": [chunk.source for chunk in result.sources],
        "output": str(output_path),
        "sentences": len(chunks),
        "first_audio_seconds": None if first_audio_at is None else round(first_audio_at - started, 2),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask the local assistant by voice or from an audio file.")
    parser.add_argument("--setup", action="store_true", help="Download the Piper runtime and voice, then exit.")
    parser.add_argument("--question", help="Answer a typed question and write spoken audio.")
    parser.add_argument("--audio", type=Path, help="Transcribe a WAV or other audio file, then answer.")
    parser.add_argument("--mic", action="store_true", help="Record from the microphone, then answer.")
    parser.add_argument("--play", action="store_true", help="Play each spoken sentence as it is generated.")
    parser.add_argument("--out", type=Path, default=None, help="Output WAV path.")
    parser.add_argument("--make-sample", type=Path, help="Write a spoken sample question to this WAV path.")
    parser.add_argument("--sample-text", default="Who is the CEO of Neutrotex?")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_stdout()
    args = parse_args(argv)
    settings = load_settings()
    settings.paths.logs_dir.mkdir(parents=True, exist_ok=True)

    if args.setup:
        runtime = ensure_piper_runtime(settings)
        model, _config = ensure_voice(settings)
        print(f"Piper runtime: {runtime}")
        print(f"Voice model: {model}")
        return 0

    if args.make_sample:
        ensure_piper_runtime(settings)
        ensure_voice(settings)
        from app.tts import synthesize_text

        chunks = synthesize_text(settings, args.sample_text)
        write_wav(args.make_sample, chunks, settings)
        print(f"Wrote sample audio to {args.make_sample}")
        return 0

    conversation = Conversation(settings)
    output_path = args.out or (settings.paths.logs_dir / "last-answer.wav")

    try:
        if args.mic:
            audio = record_microphone(settings)
            if audio.size == 0:
                print("No microphone audio was captured.")
                return 1
            sample_path = settings.paths.logs_dir / "last-question.wav"
            write_question_wav(sample_path, audio, settings.stt.sample_rate)
            transcript = transcribe_audio(settings, audio)
            print(f"Transcript: {transcript or '(empty)'}")
            if not transcript:
                print(fallback_message(settings))
                return 0
            summary = answer_with_voice(conversation, transcript, output_path, play=args.play or True)
            print(f"Saved answer audio to {summary['output']}")
            return 0

        if args.audio:
            started = time.perf_counter()
            transcript = transcribe_audio(settings, args.audio)
            print(f"Transcript: {transcript or '(empty)'}")
            print(f"Transcription took {time.perf_counter() - started:.2f}s")
            if not transcript:
                print("No speech was detected after silence trimming.")
                return 0
            summary = answer_with_voice(conversation, transcript, output_path, play=args.play)
            print(f"Saved answer audio to {summary['output']}")
            return 0

        if args.question:
            summary = answer_with_voice(conversation, args.question, output_path, play=args.play)
            print(f"Saved answer audio to {summary['output']}")
            return 0

        print("Voice assistant. Press Enter to record, or type a question. /quit exits.")
        while True:
            typed = input("You (Enter to talk): ").strip()
            if typed.lower() in {"/quit", "/exit", "quit", "exit"}:
                break
            if typed == "/reset":
                conversation.reset()
                print("Conversation memory cleared.")
                continue
            if typed:
                question = typed
            else:
                audio = record_microphone(settings)
                question = transcribe_audio(settings, audio) if audio.size else ""
                print(f"Transcript: {question or '(empty)'}")
                if not question:
                    print("I did not catch that. Please try again.")
                    continue
            answer_with_voice(conversation, question, output_path, play=True)
            print(f"Saved answer audio to {output_path}")
            print()
    except LlmError as exc:
        print(f"Assistant error: {exc}")
        return 1
    except FileNotFoundError as exc:
        print(str(exc))
        return 1
    except KeyboardInterrupt:
        print()
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
