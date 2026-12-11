"""Synthesize speech with the MIT-licensed Piper runtime and a public-domain English voice."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests

from app.config import Settings
from app.speech_text import clean_for_speech, split_sentences

logger = logging.getLogger(__name__)

VOICE_FILES = {
    "en_US-ljspeech-medium": (
        "en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx",
        "en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx.json",
        "en/en_US/ljspeech/medium/MODEL_CARD",
    ),
    "en_US-ljspeech-high": (
        "en/en_US/ljspeech/high/en_US-ljspeech-high.onnx",
        "en/en_US/ljspeech/high/en_US-ljspeech-high.onnx.json",
        "en/en_US/ljspeech/high/MODEL_CARD",
    ),
    "en_US-norman-medium": (
        "en/en_US/norman/medium/en_US-norman-medium.onnx",
        "en/en_US/norman/medium/en_US-norman-medium.onnx.json",
        "en/en_US/norman/medium/MODEL_CARD",
    ),
}


@dataclass
class SpokenAudio:
    pcm: bytes
    sample_rate: int
    text: str


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=180) as response:
        response.raise_for_status()
        with temporary.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    temporary.replace(destination)


def piper_executable(settings: Settings) -> Path:
    name = "piper.exe" if platform.system() == "Windows" else "piper"
    direct = settings.tts.runtime_dir / name
    if direct.exists():
        return direct
    matches = list(settings.tts.runtime_dir.rglob(name))
    if matches:
        return matches[0]
    return direct


def runtime_archive_name() -> str:
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Windows":
        return "piper_windows_amd64.zip"
    if system == "Darwin":
        return "piper_macos_aarch64.tar.gz" if "arm" in machine or "aarch64" in machine else "piper_macos_x64.tar.gz"
    if "aarch64" in machine or "arm64" in machine:
        return "piper_linux_aarch64.tar.gz"
    return "piper_linux_x86_64.tar.gz"


def ensure_piper_runtime(settings: Settings) -> Path:
    """Download the MIT Piper release if the executable is not already present."""
    executable = piper_executable(settings)
    if executable.exists():
        return executable

    archive_name = runtime_archive_name()
    url = (
        "https://github.com/rhasspy/piper/releases/download/"
        f"{settings.tts.piper_release}/{archive_name}"
    )
    settings.tts.runtime_dir.mkdir(parents=True, exist_ok=True)
    archive_path = settings.tts.runtime_dir / archive_name
    logger.info("Downloading Piper runtime %s", archive_name)
    _download(url, archive_path)
    if archive_name.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(settings.tts.runtime_dir)
    else:
        import tarfile

        with tarfile.open(archive_path, "r:gz") as archive:
            archive.extractall(settings.tts.runtime_dir)
    executable = piper_executable(settings)
    if not executable.exists():
        raise FileNotFoundError("Piper executable was not found after download.")
    if platform.system() != "Windows":
        executable.chmod(executable.stat().st_mode | 0o111)
    return executable


def voice_paths(settings: Settings) -> tuple[Path, Path]:
    voice = settings.tts.voice
    model = settings.tts.voice_dir / f"{voice}.onnx"
    config = settings.tts.voice_dir / f"{voice}.onnx.json"
    return model, config


def ensure_voice(settings: Settings) -> tuple[Path, Path]:
    """Download the configured Piper voice if it is missing."""
    model, config = voice_paths(settings)
    if model.exists() and config.exists():
        return model, config
    files = VOICE_FILES.get(settings.tts.voice)
    if files is None:
        raise FileNotFoundError(
            f"Voice {settings.tts.voice} is not in the download map. "
            "Place the .onnx and .onnx.json files in the Piper voice folder."
        )
    base = "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
    logger.info("Downloading Piper voice %s", settings.tts.voice)
    _download(base + files[0], model)
    _download(base + files[1], config)
    card = settings.tts.voice_dir / f"{settings.tts.voice}.MODEL_CARD"
    try:
        _download(base + files[2], card)
    except requests.RequestException:
        logger.warning("Could not download the voice model card.")
    return model, config


def voice_sample_rate(settings: Settings) -> int:
    _model, config = voice_paths(settings)
    if config.exists():
        payload = json.loads(config.read_text(encoding="utf-8"))
        rate = payload.get("audio", {}).get("sample_rate")
        if rate:
            return int(rate)
    return settings.tts.sample_rate


def synthesize_sentence(settings: Settings, sentence: str) -> SpokenAudio:
    """Generate raw PCM audio for one cleaned sentence."""
    spoken = clean_for_speech(sentence)
    if not spoken:
        return SpokenAudio(pcm=b"", sample_rate=voice_sample_rate(settings), text="")
    executable = ensure_piper_runtime(settings)
    model, _config = ensure_voice(settings)
    command = [
        str(executable),
        "--model",
        str(model),
        "--output_raw",
        "--length_scale",
        str(settings.tts.length_scale),
    ]
    completed = subprocess.run(
        command,
        input=spoken.encode("utf-8"),
        capture_output=True,
        check=False,
        cwd=str(executable.parent),
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Piper synthesis failed: {detail or completed.returncode}")
    return SpokenAudio(pcm=completed.stdout, sample_rate=voice_sample_rate(settings), text=spoken)


def silence_bytes(settings: Settings, sample_rate: int) -> bytes:
    frames = int(sample_rate * settings.tts.sentence_silence_ms / 1000)
    return b"\x00\x00" * max(frames, 0)


def synthesize_text(settings: Settings, text: str) -> list[SpokenAudio]:
    """Synthesize each sentence separately so audio can start before the full answer exists."""
    chunks: list[SpokenAudio] = []
    for sentence in split_sentences(clean_for_speech(text)):
        audio = synthesize_sentence(settings, sentence)
        if audio.pcm:
            chunks.append(audio)
    return chunks


def write_wav(path: Path, chunks: list[SpokenAudio], settings: Settings) -> None:
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    sample_rate = chunks[0].sample_rate if chunks else settings.tts.sample_rate
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        pause = silence_bytes(settings, sample_rate)
        for index, chunk in enumerate(chunks):
            handle.writeframes(chunk.pcm)
            if index < len(chunks) - 1:
                handle.writeframes(pause)


def play_pcm(pcm: bytes, sample_rate: int) -> None:
    """Play PCM audio when an output device is available."""
    if not pcm:
        return
    import numpy as np
    import sounddevice as sd

    samples = np.frombuffer(pcm, dtype=np.int16)
    sd.play(samples, sample_rate)
    sd.wait()
