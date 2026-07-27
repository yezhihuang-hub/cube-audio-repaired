"""Sherpa-ONNX Qwen3-ASR backend with the same contract as the HF backend.

Sherpa-ONNX FP32 is the production default.  The source-only Transformers
runtime remains available through ``QWEN3_ASR_BACKEND=transformers`` so both
implementations keep the exact same HTTP, VAD, diarization, and result
contracts.
"""

from __future__ import annotations

from collections.abc import Sequence
import importlib
from pathlib import Path
import re
import threading
from typing import Any

import numpy as np

from audio.service.asr.qwen3_asr_backend import (
    _LANGUAGE_NAMES,
    _broadcast,
    _normalize_language,
    _positive_integer,
    _prepare_samples,
)


DEFAULT_SHERPA_QWEN3_MODEL_DIR = (
    "sherpa-onnx-qwen3-asr-0.6B-fp32/model_0.6B"
)
DEFAULT_SHERPA_QWEN3_ENCODER_FILE = "encoder.onnx"
DEFAULT_SHERPA_QWEN3_DECODER_FILE = "decoder.onnx"
SHERPA_QWEN3_SUPPORT_FILES = (
    "conv_frontend.onnx",
    "tokenizer/merges.txt",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
)

_HOTWORD_SEPARATOR = re.compile(r"[,，、;；|\r\n]+")
_WHITESPACE = re.compile(r"\s+")
_MAX_HOTWORDS = 256
_MAX_HOTWORD_CHARACTERS = 4096


class SherpaQwen3ASRStartupError(RuntimeError):
    """The selected Sherpa Qwen3 recognizer could not become ready."""


class SherpaQwen3ASRInferenceError(RuntimeError):
    """A loaded Sherpa Qwen3 recognizer failed during decoding."""


def normalize_sherpa_hotwords(hotwords: str | None) -> str | None:
    """Normalize the legacy AIOS string to Sherpa Qwen3 comma syntax."""

    if hotwords is None:
        return None
    if not isinstance(hotwords, str):
        raise TypeError("hotwords must be a string or None")

    terms: list[str] = []
    seen: set[str] = set()
    for raw_term in _HOTWORD_SEPARATOR.split(hotwords.strip()):
        term = _WHITESPACE.sub(" ", raw_term).strip()
        if not term:
            continue
        folded = term.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        terms.append(term)

    if not terms:
        return None
    if len(terms) > _MAX_HOTWORDS:
        raise ValueError(
            f"hotwords contains {len(terms)} terms; maximum is {_MAX_HOTWORDS}"
        )
    normalized = ",".join(terms)
    if len(normalized) > _MAX_HOTWORD_CHARACTERS:
        raise ValueError(
            "normalized hotwords are too long; "
            f"maximum is {_MAX_HOTWORD_CHARACTERS} characters"
        )
    return normalized


def normalize_sherpa_language(language: str | None) -> str | None:
    """Return the canonical language name expected by Sherpa Qwen3-ASR."""

    normalized = _normalize_language(language)
    if normalized is None:
        return None
    return _LANGUAGE_NAMES.get(normalized, normalized)


def _model_filename(value: str, *, name: str) -> str:
    filename = str(value).strip()
    if (
        not filename
        or Path(filename).name != filename
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or not filename.lower().endswith(".onnx")
    ):
        raise ValueError(f"{name} must be an ONNX filename, not a path")
    return filename


def sherpa_qwen3_model_files(
    encoder_filename: str = DEFAULT_SHERPA_QWEN3_ENCODER_FILE,
    decoder_filename: str = DEFAULT_SHERPA_QWEN3_DECODER_FILE,
) -> tuple[str, ...]:
    """Return every runtime artifact, including FP32 external tensor data."""

    encoder = _model_filename(
        encoder_filename, name="SHERPA_QWEN3_ENCODER_FILE"
    )
    decoder = _model_filename(
        decoder_filename, name="SHERPA_QWEN3_DECODER_FILE"
    )
    files = [*SHERPA_QWEN3_SUPPORT_FILES, encoder, decoder]
    if ".int8." not in encoder.lower():
        files.append(f"{encoder}.data")
    if ".int8." not in decoder.lower():
        files.append(f"{decoder}.data")
    return tuple(files)


class SherpaQwen3ASRBackend:
    """Lazy, mock-friendly wrapper around ``OfflineRecognizer.from_qwen3_asr``."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        provider: str = "cpu",
        num_threads: int = 4,
        max_total_len: int = 512,
        max_new_tokens: int = 256,
        batch_size: int = 4,
        encoder_filename: str = DEFAULT_SHERPA_QWEN3_ENCODER_FILE,
        decoder_filename: str = DEFAULT_SHERPA_QWEN3_DECODER_FILE,
        recognizer: Any | None = None,
        sherpa_module: Any | None = None,
    ):
        self.model_dir = str(Path(model_dir).expanduser().resolve())
        self.provider = str(provider).strip().lower()
        if self.provider not in {"cpu", "cuda"}:
            raise ValueError("SHERPA_PROVIDER must be 'cpu' or 'cuda'")
        self.device = self.provider
        self.encoder_filename = _model_filename(
            encoder_filename, name="SHERPA_QWEN3_ENCODER_FILE"
        )
        self.decoder_filename = _model_filename(
            decoder_filename, name="SHERPA_QWEN3_DECODER_FILE"
        )
        encoder_is_int8 = ".int8." in self.encoder_filename.lower()
        decoder_is_int8 = ".int8." in self.decoder_filename.lower()
        if encoder_is_int8 and decoder_is_int8:
            self.dtype = "int8-onnx"
        elif not encoder_is_int8 and not decoder_is_int8:
            self.dtype = "fp32-onnx"
        else:
            self.dtype = "mixed-onnx"
        self.num_threads = _positive_integer(
            num_threads, name="SHERPA_NUM_THREADS"
        )
        self.max_total_len = _positive_integer(
            max_total_len, name="SHERPA_QWEN3_MAX_TOTAL_LEN"
        )
        self.max_new_tokens = _positive_integer(
            max_new_tokens, name="QWEN3_ASR_MAX_NEW_TOKENS"
        )
        self.batch_size = _positive_integer(
            batch_size, name="QWEN3_ASR_BATCH_SIZE"
        )
        self._recognizer = recognizer
        self._sherpa_module = sherpa_module
        self._load_lock = threading.RLock()
        self._inference_lock = threading.RLock()

    @property
    def is_loaded(self) -> bool:
        return self._recognizer is not None

    @property
    def required_paths(self) -> tuple[Path, ...]:
        root = Path(self.model_dir)
        return tuple(
            root / relative
            for relative in sherpa_qwen3_model_files(
                self.encoder_filename,
                self.decoder_filename,
            )
        )

    def load(self) -> None:
        if self.is_loaded:
            return
        with self._load_lock:
            if self.is_loaded:
                return

            missing = [
                str(path)
                for path in self.required_paths
                if not path.is_file() or path.stat().st_size <= 0
            ]
            if missing:
                raise SherpaQwen3ASRStartupError(
                    "Sherpa Qwen3-ASR model is incomplete; missing="
                    + ", ".join(missing)
                )

            try:
                module = self._sherpa_module or importlib.import_module(
                    "sherpa_onnx"
                )
                factory = getattr(
                    getattr(module, "OfflineRecognizer"),
                    "from_qwen3_asr",
                )
            except (AttributeError, ImportError, ModuleNotFoundError) as exc:
                raise SherpaQwen3ASRStartupError(
                    "installed sherpa-onnx does not provide Qwen3-ASR; "
                    "version 1.12.34 or newer is required"
                ) from exc

            root = Path(self.model_dir)
            try:
                self._recognizer = factory(
                    conv_frontend=str(root / "conv_frontend.onnx"),
                    encoder=str(root / self.encoder_filename),
                    decoder=str(root / self.decoder_filename),
                    tokenizer=str(root / "tokenizer"),
                    num_threads=self.num_threads,
                    sample_rate=16_000,
                    feature_dim=128,
                    decoding_method="greedy_search",
                    provider=self.provider,
                    max_total_len=self.max_total_len,
                    max_new_tokens=self.max_new_tokens,
                    temperature=1e-6,
                    top_p=0.8,
                    seed=42,
                )
            except Exception as exc:
                self._recognizer = None
                raise SherpaQwen3ASRStartupError(
                    f"failed to load Sherpa Qwen3-ASR from {root}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

    def transcribe(
        self,
        samples: np.ndarray,
        language: str | None = "zh-CN",
        hotwords: str | None = None,
    ) -> str:
        return self.transcribe_batch(
            [samples], language=language, hotwords=hotwords
        )[0]

    def transcribe_batch(
        self,
        samples: Sequence[np.ndarray],
        *,
        language: str | None | Sequence[str | None] = "zh-CN",
        hotwords: str | None | Sequence[str | None] = None,
    ) -> list[str]:
        waveforms = [_prepare_samples(item) for item in samples]
        if not waveforms:
            return []

        languages = [
            normalize_sherpa_language(value)
            for value in _broadcast(
                language, size=len(waveforms), name="language"
            )
        ]
        normalized_hotwords = [
            normalize_sherpa_hotwords(value)
            for value in _broadcast(
                hotwords, size=len(waveforms), name="hotwords"
            )
        ]
        self.load()
        assert self._recognizer is not None

        output: list[str] = []
        with self._inference_lock:
            for start in range(0, len(waveforms), self.batch_size):
                stop = min(start + self.batch_size, len(waveforms))
                streams: list[Any] = []
                try:
                    for waveform, selected_language, selected_hotwords in zip(
                        waveforms[start:stop],
                        languages[start:stop],
                        normalized_hotwords[start:stop],
                        strict=True,
                    ):
                        stream = self._recognizer.create_stream()
                        if selected_hotwords is not None:
                            stream.set_option("hotwords", selected_hotwords)
                        if selected_language is not None:
                            stream.set_option("language", selected_language)
                        stream.accept_waveform(16_000, waveform)
                        streams.append(stream)
                    self._recognizer.decode_streams(streams)
                    output.extend(
                        str(stream.result.text or "").strip()
                        for stream in streams
                    )
                except Exception as exc:
                    raise SherpaQwen3ASRInferenceError(
                        "Sherpa Qwen3-ASR inference failed for batch "
                        f"{start // self.batch_size + 1}: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
        return output


__all__ = [
    "DEFAULT_SHERPA_QWEN3_DECODER_FILE",
    "DEFAULT_SHERPA_QWEN3_ENCODER_FILE",
    "DEFAULT_SHERPA_QWEN3_MODEL_DIR",
    "SHERPA_QWEN3_SUPPORT_FILES",
    "SherpaQwen3ASRBackend",
    "SherpaQwen3ASRInferenceError",
    "SherpaQwen3ASRStartupError",
    "normalize_sherpa_language",
    "normalize_sherpa_hotwords",
    "sherpa_qwen3_model_files",
]
