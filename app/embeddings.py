"""Local embedding model loading, with an ONNX path when the default stack cannot start."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import requests

from app.config import Settings, resolve_device

logger = logging.getLogger(__name__)

MODEL_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "onnx/model.onnx",
)


class TokenizerAdapter:
    """Expose the tokenizer methods used by the chunker."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return str(self._tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens))


class OnnxEmbedder:
    """Run BGE embeddings locally with ONNX Runtime and the model tokenizer."""

    def __init__(self, model_dir: Path, device: str) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = TokenizerAdapter(Tokenizer.from_file(str(model_dir / "tokenizer.json")))
        self._raw_tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._raw_tokenizer.enable_truncation(max_length=512)
        providers = ["CPUExecutionProvider"]
        available = ort.get_available_providers()
        if device == "cuda" and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        logger.info("Loading ONNX embedding model from %s with %s", model_dir, providers[0])
        self.session = ort.InferenceSession(str(model_dir / "onnx" / "model.onnx"), providers=providers)
        self.input_names = {item.name for item in self.session.get_inputs()}

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        del show_progress_bar, convert_to_numpy
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        vectors: list[np.ndarray] = []
        for start in range(0, len(texts), max(batch_size, 1)):
            batch = texts[start : start + max(batch_size, 1)]
            vectors.append(self._encode_batch(batch, normalize_embeddings))
        return np.vstack(vectors)

    def _encode_batch(self, texts: list[str], normalize: bool) -> np.ndarray:
        encoded = self._raw_tokenizer.encode_batch(texts)
        max_len = max((len(item.ids) for item in encoded), default=1)
        input_ids = np.zeros((len(encoded), max_len), dtype=np.int64)
        attention = np.zeros((len(encoded), max_len), dtype=np.int64)
        token_types = np.zeros((len(encoded), max_len), dtype=np.int64)
        for row, item in enumerate(encoded):
            length = len(item.ids)
            input_ids[row, :length] = item.ids
            attention[row, :length] = item.attention_mask
            token_types[row, :length] = item.type_ids
        feeds: dict[str, np.ndarray] = {}
        if "input_ids" in self.input_names:
            feeds["input_ids"] = input_ids
        if "attention_mask" in self.input_names:
            feeds["attention_mask"] = attention
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = token_types
        outputs = self.session.run(None, feeds)
        hidden = np.asarray(outputs[0])
        # BGE uses the CLS token as the sentence embedding.
        pooled = hidden[:, 0, :] if hidden.ndim == 3 else hidden
        if normalize:
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            pooled = pooled / np.clip(norms, 1e-12, None)
        return pooled.astype(np.float32)


def _model_dir(settings: Settings) -> Path:
    safe_name = settings.embeddings.model_name.replace("/", "--")
    cache_root = settings.project_root / "models" / "embeddings"
    configured = settings.raw.get("embeddings", {}).get("cache_dir")
    if configured:
        cache_root = Path(str(configured))
        if not cache_root.is_absolute():
            cache_root = settings.project_root / cache_root
    return cache_root / safe_name


def _download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with temporary.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    temporary.replace(destination)


def ensure_onnx_model(settings: Settings) -> Path:
    """Download the ONNX export of the configured embedding model if it is missing."""
    model_dir = _model_dir(settings)
    base = f"https://huggingface.co/{settings.embeddings.model_name}/resolve/main"
    for relative in MODEL_FILES:
        target = model_dir / relative
        if target.exists() and target.stat().st_size > 0:
            continue
        logger.info("Downloading %s", relative)
        _download_file(f"{base}/{relative}", target)
    return model_dir


def load_embedding_model(settings: Settings) -> Any:
    """Load sentence-transformers when it starts, otherwise use the local ONNX model."""
    device = resolve_device(settings.embeddings.device)
    try:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model %s on %s", settings.embeddings.model_name, device)
        return SentenceTransformer(settings.embeddings.model_name, device=device)
    except Exception as exc:
        logger.warning(
            "sentence-transformers could not start (%s). Using the local ONNX embedding model instead.",
            exc,
        )
        model_dir = ensure_onnx_model(settings)
        return OnnxEmbedder(model_dir, device)
