"""Transcription provider interface and local Whisper-backed implementation."""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

import numpy as np
import soundfile as sf

from app.audio.models import AudioClip
from app.inference.linguistic.models import TranscriptResult, TranscriptSegment

logger = logging.getLogger("autoace.linguistic.transcription")


class TranscriptionProvider(Protocol):
    name: str

    def transcribe(self, clip: AudioClip) -> TranscriptResult: ...


@dataclass(frozen=True)
class TranscriptionConfig:
    enabled: bool = True
    engine: str = "faster_whisper"  # faster_whisper | openai_whisper | stub
    model_size: str = "base"
    device: str = "auto"  # auto | cpu | cuda
    compute_type: str = "default"  # faster-whisper: int8/float16/default
    language: str | None = None
    beam_size: int = 1
    vad_filter: bool = True


class StubTranscriptionProvider:
    """Deterministic stub for unit tests — no model download."""

    name = "stub_transcription"

    def __init__(
        self,
        text: str = "",
        *,
        segments: list[TranscriptSegment] | None = None,
        language: str | None = "en",
        latency_ms: float = 1.0,
    ) -> None:
        self._text = text
        self._segments = segments or []
        self._language = language
        self._latency_ms = latency_ms

    def transcribe(self, clip: AudioClip) -> TranscriptResult:
        segments = self._segments or (
            [TranscriptSegment(text=self._text, start_seconds=0.0, end_seconds=clip.duration_seconds)]
            if self._text
            else []
        )
        return TranscriptResult(
            text=self._text,
            language=self._language,
            segments=segments,
            model_name="stub",
            device="cpu",
            latency_ms=self._latency_ms,
            engine=self.name,
        )


class FasterWhisperTranscriptionProvider:
    """Local ASR via faster-whisper (CTranslate2). No paid external API."""

    name = "faster_whisper"

    def __init__(self, config: TranscriptionConfig | None = None) -> None:
        self.config = config or TranscriptionConfig()
        self._model: Any = None
        self._resolved_device: str | None = None

    def _resolve_device(self) -> str:
        if self.config.device != "auto":
            return self.config.device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:  # noqa: BLE001
            pass
        return "cpu"

    def _compute_type(self, device: str) -> str:
        if self.config.compute_type != "default":
            return self.config.compute_type
        return "float16" if device == "cuda" else "int8"

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Install optional deps: "
                "pip install -e './backend[linguistic]'"
            ) from exc

        device = self._resolve_device()
        compute_type = self._compute_type(device)
        logger.info(
            "loading_faster_whisper model=%s device=%s compute_type=%s",
            self.config.model_size,
            device,
            compute_type,
        )
        self._model = WhisperModel(
            self.config.model_size,
            device=device,
            compute_type=compute_type,
        )
        self._resolved_device = device
        return self._model

    def transcribe(self, clip: AudioClip) -> TranscriptResult:
        started = perf_counter()
        model = self._load_model()
        device = self._resolved_device or self._resolve_device()

        with tempfile.TemporaryDirectory(prefix="autoace-asr-") as tmp:
            wav_path = Path(tmp) / "clip.wav"
            sf.write(
                str(wav_path),
                clip.as_float32(),
                clip.sample_rate,
                subtype="PCM_16",
            )
            segments_iter, info = model.transcribe(
                str(wav_path),
                beam_size=self.config.beam_size,
                language=self.config.language,
                vad_filter=self.config.vad_filter,
                word_timestamps=False,
            )
            segments: list[TranscriptSegment] = []
            texts: list[str] = []
            for seg in segments_iter:
                text = (seg.text or "").strip()
                if not text:
                    continue
                texts.append(text)
                avg_logprob = getattr(seg, "avg_logprob", None)
                conf = None
                if avg_logprob is not None:
                    # Map logprob into a rough (0,1) confidence without claiming calibration.
                    conf = float(1.0 / (1.0 + np.exp(-float(avg_logprob))))
                segments.append(
                    TranscriptSegment(
                        text=text,
                        start_seconds=float(seg.start) if seg.start is not None else None,
                        end_seconds=float(seg.end) if seg.end is not None else None,
                        confidence=conf,
                    )
                )

        latency_ms = (perf_counter() - started) * 1000.0
        language = getattr(info, "language", None)
        return TranscriptResult(
            text=" ".join(texts).strip(),
            language=language,
            segments=segments,
            model_name=str(self.config.model_size),
            device=device,
            latency_ms=latency_ms,
            engine=self.name,
        )


def build_transcription_provider(config: TranscriptionConfig) -> TranscriptionProvider:
    engine = config.engine.lower().strip()
    if engine in {"stub", "none", "off"} or not config.enabled:
        return StubTranscriptionProvider()
    if engine in {"faster_whisper", "whisper"}:
        return FasterWhisperTranscriptionProvider(config)
    raise ValueError(f"Unknown transcription engine: {config.engine}")
