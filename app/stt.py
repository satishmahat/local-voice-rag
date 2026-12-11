"""Transcribe speech locally with faster-whisper and Silero voice activity detection."""

from __future__ import annotations

import logging
import platform
from pathlib import Path
from typing import Any

import numpy as np

from app.config import Settings

logger = logging.getLogger(__name__)

_MODEL: Any = None
_MODEL_KEY: tuple[str, str, str] | None = None


def _load_whisper_model(settings: Settings, device: str, compute_type: str) -> Any:
    from faster_whisper import WhisperModel

    settings.stt.download_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Loading faster-whisper %s on %s (%s)", settings.stt.model_name, device, compute_type)
    return WhisperModel(
        settings.stt.model_name,
        device=device,
        compute_type=compute_type,
        download_root=str(settings.stt.download_dir),
    )


def cuda_runtime_available() -> bool:
    """Return True only when the CUDA libraries CTranslate2 needs can be loaded."""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() <= 0:
            return False
    except Exception:
        return False
    if platform.system() == "Windows":
        import ctypes

        try:
            ctypes.WinDLL("cublas64_12.dll")
        except OSError:
            logger.info("CUDA device found, but cublas64_12.dll is not available. Using CPU for transcription.")
            return False
    return True


def whisper_device(settings: Settings) -> str:
    """Use CUDA for transcription when CTranslate2 can see a GPU and load CUDA libraries."""
    preference = settings.stt.device
    if preference == "cpu":
        return "cpu"
    if preference == "cuda":
        return "cuda" if cuda_runtime_available() else "cpu"
    return "cuda" if cuda_runtime_available() else "cpu"


def load_whisper(settings: Settings) -> Any:
    global _MODEL, _MODEL_KEY
    device = whisper_device(settings)
    compute_type = settings.stt.compute_type_cuda if device == "cuda" else settings.stt.compute_type_cpu
    key = (settings.stt.model_name, device, compute_type)
    if _MODEL is not None and _MODEL_KEY == key:
        return _MODEL

    try:
        _MODEL = _load_whisper_model(settings, device, compute_type)
        _MODEL_KEY = key
    except Exception as exc:
        if device != "cuda":
            raise
        logger.warning("CUDA transcription failed (%s). Falling back to CPU int8.", exc)
        _MODEL = _load_whisper_model(settings, "cpu", settings.stt.compute_type_cpu)
        _MODEL_KEY = (settings.stt.model_name, "cpu", settings.stt.compute_type_cpu)
    return _MODEL


def transcribe_audio(settings: Settings, audio: str | Path | np.ndarray) -> str:
    """Return the English transcript, with silence removed by Silero VAD."""
    source: str | np.ndarray
    if isinstance(audio, (str, Path)):
        source = str(audio)
    else:
        source = np.asarray(audio, dtype=np.float32)

    def run(model: Any) -> str:
        segments, _info = model.transcribe(
            source,
            language=settings.stt.language,
            beam_size=settings.stt.beam_size,
            vad_filter=settings.stt.vad_filter,
            vad_parameters={
                "min_silence_duration_ms": settings.stt.vad_min_silence_ms,
                "speech_pad_ms": 200,
            },
            condition_on_previous_text=False,
        )
        parts = [segment.text.strip() for segment in segments if segment.text and segment.text.strip()]
        return " ".join(parts).strip()

    model = load_whisper(settings)
    try:
        return run(model)
    except Exception as exc:
        if _MODEL_KEY is None or _MODEL_KEY[1] != "cuda":
            raise
        logger.warning("CUDA transcription failed (%s). Retrying on CPU int8.", exc)
        global _MODEL
        _MODEL = _load_whisper_model(settings, "cpu", settings.stt.compute_type_cpu)
        globals()["_MODEL_KEY"] = (settings.stt.model_name, "cpu", settings.stt.compute_type_cpu)
        return run(_MODEL)


def record_microphone(settings: Settings) -> np.ndarray:
    """Record until the user presses Enter, or until the configured time limit."""
    import queue
    import threading

    import sounddevice as sd

    frames: queue.Queue[np.ndarray] = queue.Queue()
    stop = threading.Event()

    def callback(indata: np.ndarray, _frames: int, _time: Any, status: Any) -> None:
        if status:
            logger.warning("Microphone status: %s", status)
        frames.put(indata.copy())

    print("Recording. Press Enter to stop.")
    stream = sd.InputStream(
        samplerate=settings.stt.sample_rate,
        channels=1,
        dtype="float32",
        callback=callback,
    )
    waiter = threading.Thread(target=lambda: (input(), stop.set()), daemon=True)
    with stream:
        waiter.start()
        collected: list[np.ndarray] = []
        elapsed = 0.0
        block = 0.1
        while not stop.is_set() and elapsed < settings.stt.max_record_seconds:
            try:
                collected.append(frames.get(timeout=block))
            except queue.Empty:
                pass
            elapsed += block
    if not collected:
        return np.zeros(0, dtype=np.float32)
    audio = np.concatenate(collected, axis=0).reshape(-1)
    return audio.astype(np.float32)
