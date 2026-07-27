"""Small, mock-friendly Transformers backend for Qwen3-ASR.

The rest of the audio pipeline already owns decoding, 16 kHz resampling, VAD,
speaker diarization, and timestamp assignment.  This module intentionally does
one job: turn one or more 16 kHz mono numpy waveforms into text.

Heavy runtime dependencies are imported only by :meth:`Qwen3ASRBackend.load`.
Importing the FastAPI application therefore remains cheap, and a missing
PyTorch/Transformers installation produces a focused startup error instead of
an unrelated module-import failure.
"""

from __future__ import annotations

from contextlib import nullcontext
import importlib
import os
import re
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np


DEFAULT_QWEN3_ASR_MODEL = "Qwen/Qwen3-ASR-0.6B-hf"
DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_BATCH_SIZE = 4

_HOTWORD_SEPARATOR = re.compile(r"[,，、;；|\r\n]+")
_WHITESPACE = re.compile(r"\s+")
_MAX_HOTWORDS = 256
_MAX_PROMPT_CHARACTERS = 4096
_LANGUAGE_NAMES = {
    "ar": "Arabic",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fa": "Persian",
    "fi": "Finnish",
    "fil": "Filipino",
    "fr": "French",
    "hi": "Hindi",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "mk": "Macedonian",
    "ms": "Malay",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sv": "Swedish",
    "th": "Thai",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "yue": "Cantonese",
    "zh": "Chinese",
}


class Qwen3ASRStartupError(RuntimeError):
    """Qwen3-ASR could not be loaded and the service must not report ready."""


class Qwen3ASRInferenceError(RuntimeError):
    """A loaded Qwen3-ASR backend failed to transcribe a request."""


def normalize_hotwords(hotwords: str | None) -> str | None:
    """Convert the legacy AIOS hotword string to Qwen3-ASR context.

    The legacy interface accepts a single string.  Commas, Chinese commas,
    ideographic commas, semicolons, pipes, and newlines are treated as term
    separators.  Empty values and duplicates are discarded while preserving
    order.  The returned text follows the official Qwen3-ASR prompt convention,
    for example ``"Vocabulary: AIOS, 摩尔线程."``.
    """

    if hotwords is None:
        return None
    if not isinstance(hotwords, str):
        raise TypeError("hotwords must be a string or None")

    value = hotwords.strip()
    if not value:
        return None

    terms: list[str] = []
    seen: set[str] = set()
    for raw_term in _HOTWORD_SEPARATOR.split(value):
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

    prompt = f"Vocabulary: {', '.join(terms)}."
    if len(prompt) > _MAX_PROMPT_CHARACTERS:
        raise ValueError(
            "normalized hotword prompt is too long; "
            f"maximum is {_MAX_PROMPT_CHARACTERS} characters"
        )
    return prompt


def _positive_integer(value: int | str, *, name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return parsed


def _normalize_device(value: str) -> str:
    normalized = str(value).strip().lower()
    if normalized not in {"auto", "cuda", "cpu"}:
        raise ValueError("QWEN3_ASR_DEVICE must be one of: auto, cuda, cpu")
    return normalized


def _normalize_dtype(value: str) -> str:
    aliases = {
        "auto": "auto",
        "float32": "float32",
        "fp32": "float32",
        "float16": "float16",
        "fp16": "float16",
        "bfloat16": "bfloat16",
        "bf16": "bfloat16",
    }
    normalized = aliases.get(str(value).strip().lower())
    if normalized is None:
        raise ValueError(
            "QWEN3_ASR_DTYPE must be one of: auto, float32, float16, bfloat16"
        )
    return normalized


def _normalize_language(language: str | None) -> str | None:
    if language is None:
        return None
    if not isinstance(language, str):
        raise TypeError("language must be a string or None")
    value = language.strip()
    if not value or value.lower() == "auto":
        return None

    normalized = value.replace("_", "-")
    lowered = normalized.lower()
    aliases = {
        "zh-cn": "zh",
        "zh-hans": "zh",
        "cmn": "zh",
        "chinese": "zh",
        "en-us": "en",
        "en-gb": "en",
        "english": "en",
        "yue-hk": "yue",
        "cantonese": "yue",
    }
    if lowered in aliases:
        return aliases[lowered]
    # Qwen accepts both ISO language codes and canonical language names.
    return lowered if len(lowered) in {2, 3} else value


def _language_prefill(language: str | None) -> str:
    if language is None:
        return ""
    canonical = _LANGUAGE_NAMES.get(language, language)
    return f"language {canonical}<asr_text>"


def _transcription_conversations(
    waveforms: Sequence[np.ndarray],
    languages: Sequence[str | None],
    prompts: Sequence[str | None],
) -> tuple[list[list[dict[str, Any]]], bool]:
    """Build the official chat-template form needed for real hotword context.

    Transformers 5.13.1 accepts arbitrary ``**kwargs`` on
    ``apply_transcription_request`` but forwards ``prompt`` to the feature
    extractor, where it is ignored.  The official Qwen chat-template form
    places vocabulary context in the system message and language forcing in
    the assistant prefill, so use that form directly.
    """

    force_any_language = any(language is not None for language in languages)
    conversations: list[list[dict[str, Any]]] = []
    for waveform, language, prompt in zip(
        waveforms, languages, prompts, strict=True
    ):
        messages: list[dict[str, Any]] = []
        if prompt is not None:
            messages.append(
                {
                    "role": "system",
                    "content": [{"type": "text", "text": prompt}],
                }
            )
        messages.append(
            {
                "role": "user",
                "content": [{"type": "audio", "audio": waveform}],
            }
        )
        if force_any_language:
            messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": _language_prefill(language),
                        }
                    ],
                }
            )
        conversations.append(messages)
    return conversations, force_any_language


def _prepare_samples(samples: np.ndarray) -> np.ndarray:
    if not isinstance(samples, np.ndarray):
        raise TypeError("samples must be a numpy.ndarray containing 16 kHz mono PCM")
    if samples.ndim != 1:
        raise ValueError("samples must be a one-dimensional 16 kHz mono waveform")
    if samples.size == 0:
        raise ValueError("samples must not be empty")
    if not (
        np.issubdtype(samples.dtype, np.floating)
        or np.issubdtype(samples.dtype, np.integer)
    ):
        raise TypeError("samples must use a real integer or floating-point dtype")

    if np.issubdtype(samples.dtype, np.integer):
        info = np.iinfo(samples.dtype)
        scale = float(max(abs(info.min), info.max))
        prepared = samples.astype(np.float32) / scale
    else:
        prepared = samples.astype(np.float32, copy=False)

    if not np.isfinite(prepared).all():
        raise ValueError("samples contains NaN or infinite values")
    return np.ascontiguousarray(prepared)


def _broadcast(
    value: str | None | Sequence[str | None],
    *,
    size: int,
    name: str,
) -> list[str | None]:
    if isinstance(value, str) or value is None:
        return [value] * size
    values = list(value)
    if len(values) != size:
        raise ValueError(
            f"{name} batch size mismatch: expected {size}, got {len(values)}"
        )
    return values


class Qwen3ASRBackend:
    """Lazy Qwen3-ASR Transformers inference backend.

    Configuration can be supplied explicitly or through:

    - ``QWEN3_ASR_MODEL`` / ``QWEN3_ASR_MODEL_PATH``
    - ``QWEN3_ASR_DEVICE`` (``auto``, ``cuda``, or ``cpu``)
    - ``QWEN3_ASR_DTYPE`` (``auto``, ``float32``, ``float16``, ``bfloat16``)
    - ``QWEN3_ASR_MAX_NEW_TOKENS``
    - ``QWEN3_ASR_BATCH_SIZE``

    ``processor`` and ``model`` are injection seams for unit tests and advanced
    embedding.  They must be supplied together and avoid all model downloads.
    """

    def __init__(
        self,
        model_name_or_path: str | None = None,
        device: str | None = None,
        dtype: str | None = None,
        max_new_tokens: int | None = None,
        batch_size: int | None = None,
        *,
        processor: Any | None = None,
        model: Any | None = None,
        torch_module: Any | None = None,
    ) -> None:
        configured_model = (
            model_name_or_path
            or os.environ.get("QWEN3_ASR_MODEL")
            or os.environ.get("QWEN3_ASR_MODEL_PATH")
            or DEFAULT_QWEN3_ASR_MODEL
        )
        configured_model = str(configured_model).strip()
        if not configured_model:
            raise ValueError("QWEN3_ASR_MODEL must not be empty")

        self.model_name_or_path = configured_model
        self.device = _normalize_device(
            device or os.environ.get("QWEN3_ASR_DEVICE", "auto")
        )
        self.dtype = _normalize_dtype(
            dtype or os.environ.get("QWEN3_ASR_DTYPE", "auto")
        )
        self.max_new_tokens = _positive_integer(
            max_new_tokens
            if max_new_tokens is not None
            else os.environ.get(
                "QWEN3_ASR_MAX_NEW_TOKENS", DEFAULT_MAX_NEW_TOKENS
            ),
            name="QWEN3_ASR_MAX_NEW_TOKENS",
        )
        self.batch_size = _positive_integer(
            batch_size
            if batch_size is not None
            else os.environ.get("QWEN3_ASR_BATCH_SIZE", DEFAULT_BATCH_SIZE),
            name="QWEN3_ASR_BATCH_SIZE",
        )

        if (processor is None) != (model is None):
            raise ValueError("processor and model must be supplied together")
        self._processor = processor
        self._model = model
        self._torch = torch_module
        self._loaded = processor is not None and model is not None
        self._resolved_device: str | None = None
        self._resolved_dtype: Any | None = None
        self._load_lock = threading.RLock()
        self._inference_lock = threading.RLock()
        if self._loaded:
            self._set_eval_mode()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def processor(self) -> Any:
        if not self._loaded:
            raise Qwen3ASRStartupError("Qwen3-ASR backend has not been loaded")
        return self._processor

    @property
    def model(self) -> Any:
        if not self._loaded:
            raise Qwen3ASRStartupError("Qwen3-ASR backend has not been loaded")
        return self._model

    def _set_eval_mode(self) -> None:
        evaluator = getattr(self._model, "eval", None)
        if callable(evaluator):
            evaluator()

    def load(self) -> None:
        """Load processor and model once, wrapping failures as startup errors."""

        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return

            try:
                torch = importlib.import_module("torch")
                transformers = importlib.import_module("transformers")
            except (ImportError, ModuleNotFoundError) as exc:
                raise Qwen3ASRStartupError(
                    "Qwen3-ASR requires PyTorch and Transformers >= 5.13.0; "
                    "install the Qwen3-ASR runtime dependencies before startup"
                ) from exc

            auto_processor = getattr(transformers, "AutoProcessor", None)
            auto_model = getattr(
                transformers, "AutoModelForMultimodalLM", None
            )
            if auto_processor is None or auto_model is None:
                raise Qwen3ASRStartupError(
                    "installed Transformers does not provide native Qwen3-ASR "
                    "support; Transformers >= 5.13.0 is required"
                )

            cuda = getattr(torch, "cuda", None)
            cuda_available = cuda is not None and bool(cuda.is_available())
            if self.device == "cuda" and not cuda_available:
                raise Qwen3ASRStartupError(
                    "QWEN3_ASR_DEVICE=cuda was requested but CUDA is unavailable"
                )

            resolved_device = (
                "cuda" if self.device == "auto" and cuda_available else self.device
            )
            if resolved_device == "auto":
                resolved_device = "cpu"

            if self.dtype == "auto" and resolved_device == "cpu":
                runtime_dtype: Any = torch.float32
            elif self.dtype == "auto":
                supports_bf16 = getattr(cuda, "is_bf16_supported", None)
                runtime_dtype = (
                    torch.bfloat16
                    if callable(supports_bf16) and bool(supports_bf16())
                    else torch.float16
                )
            else:
                runtime_dtype = getattr(torch, self.dtype, None)
                if runtime_dtype is None:
                    raise Qwen3ASRStartupError(
                        f"installed PyTorch does not provide dtype {self.dtype}"
                    )

            try:
                processor = auto_processor.from_pretrained(
                    self.model_name_or_path
                )
                model_kwargs: dict[str, Any] = {"dtype": runtime_dtype}
                model = auto_model.from_pretrained(
                    self.model_name_or_path, **model_kwargs
                )
                model = model.to(resolved_device)
                self._processor = processor
                self._model = model
                self._torch = torch
                self._resolved_device = resolved_device
                self._resolved_dtype = runtime_dtype
                self._set_eval_mode()
            except Exception as exc:
                self._processor = None
                self._model = None
                self._torch = None
                raise Qwen3ASRStartupError(
                    "failed to load Qwen3-ASR model "
                    f"{self.model_name_or_path!r} on {self.device}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

            if not callable(
                getattr(self._processor, "apply_chat_template", None)
            ) or not callable(getattr(self._processor, "decode", None)):
                self._processor = None
                self._model = None
                self._torch = None
                raise Qwen3ASRStartupError(
                    "loaded processor lacks the Qwen3-ASR chat-template API; "
                    "Transformers >= 5.13.0 is required"
                )
            self._loaded = True

    def _runtime_device(self) -> Any:
        model_device = getattr(self.model, "device", None)
        if model_device is not None:
            return model_device
        return "cpu" if self.device == "auto" else self.device

    def _runtime_dtype(self) -> Any | None:
        return getattr(self.model, "dtype", None)

    def _move_inputs(self, inputs: Any) -> Any:
        mover = getattr(inputs, "to", None)
        if not callable(mover):
            raise TypeError("Qwen3-ASR processor output does not implement .to()")
        runtime_dtype = self._runtime_dtype()
        if runtime_dtype is None:
            return mover(self._runtime_device())
        return mover(self._runtime_device(), runtime_dtype)

    def _inference_context(self) -> Any:
        factory = (
            getattr(self._torch, "inference_mode", None)
            if self._torch is not None
            else None
        )
        return factory() if callable(factory) else nullcontext()

    def transcribe(
        self,
        samples: np.ndarray,
        language: str | None = "zh-CN",
        hotwords: str | None = None,
    ) -> str:
        """Transcribe one 16 kHz mono waveform to plain text."""

        return self.transcribe_batch(
            [samples], language=language, hotwords=hotwords
        )[0]

    def transcribe_batch(
        self,
        samples_list: Sequence[np.ndarray],
        language: str | None | Sequence[str | None] = "zh-CN",
        hotwords: str | None | Sequence[str | None] = None,
    ) -> list[str]:
        """Transcribe waveforms in bounded batches using one ``generate`` call each."""

        waveforms = [_prepare_samples(samples) for samples in samples_list]
        if not waveforms:
            return []

        languages = [
            _normalize_language(value)
            for value in _broadcast(
                language, size=len(waveforms), name="language"
            )
        ]
        prompts = [
            normalize_hotwords(value)
            for value in _broadcast(
                hotwords, size=len(waveforms), name="hotwords"
            )
        ]
        self.load()

        texts: list[str] = []
        with self._inference_lock:
            for start in range(0, len(waveforms), self.batch_size):
                stop = min(start + self.batch_size, len(waveforms))
                audio_batch = waveforms[start:stop]
                language_batch = languages[start:stop]
                prompt_batch = prompts[start:stop]
                conversations, force_language = _transcription_conversations(
                    audio_batch, language_batch, prompt_batch
                )

                try:
                    template_kwargs: dict[str, Any] = {
                        "tokenize": True,
                        "return_dict": True,
                    }
                    if force_language:
                        template_kwargs["continue_final_message"] = True
                    else:
                        template_kwargs["add_generation_prompt"] = True
                    inputs = self.processor.apply_chat_template(
                        conversations,
                        **template_kwargs,
                    )
                    inputs = self._move_inputs(inputs)
                    input_ids = inputs["input_ids"]
                    prompt_length = int(input_ids.shape[1])
                    with self._inference_context():
                        output = self.model.generate(
                            **inputs,
                            max_new_tokens=self.max_new_tokens,
                            do_sample=False,
                        )
                    sequences = getattr(output, "sequences", output)
                    generated_ids = sequences[:, prompt_length:]
                    decoded = self.processor.decode(
                        generated_ids,
                        return_format="transcription_only",
                    )
                    if isinstance(decoded, str):
                        decoded = [decoded]
                    decoded = list(decoded)
                    if len(decoded) != len(audio_batch):
                        raise RuntimeError(
                            "processor returned "
                            f"{len(decoded)} transcripts for "
                            f"{len(audio_batch)} waveforms"
                        )
                    texts.extend(str(text).strip() for text in decoded)
                except Exception as exc:
                    raise Qwen3ASRInferenceError(
                        "Qwen3-ASR inference failed for batch "
                        f"{start // self.batch_size + 1}: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
        return texts


__all__ = [
    "DEFAULT_QWEN3_ASR_MODEL",
    "Qwen3ASRBackend",
    "Qwen3ASRInferenceError",
    "Qwen3ASRStartupError",
    "normalize_hotwords",
]
