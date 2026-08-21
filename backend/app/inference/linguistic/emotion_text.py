"""Local text emotion / sentiment classifier behind a provider interface."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Protocol

from app.inference.linguistic.mapping import (
    CARDDIFF_SENTIMENT_MAP,
    DEFAULT_LABEL_MAP,
    map_source_scores,
)
from app.inference.linguistic.models import LinguisticEmotionEvidence

logger = logging.getLogger("autoace.linguistic.emotion_text")


class TextEmotionProvider(Protocol):
    name: str

    def analyze_text(self, text: str) -> LinguisticEmotionEvidence: ...


@dataclass(frozen=True)
class TextEmotionConfig:
    enabled: bool = True
    engine: str = "transformers"  # transformers | stub
    model_name: str = "j-hartmann/emotion-english-distilroberta-base"
    device: str = "auto"  # auto | cpu | cuda
    mapping_preset: str = "default"  # default | cardiff_sentiment
    max_length: int = 256
    # Score ASR/sentence spans then robustly aggregate (positive-aware).
    segment_aggregation: bool = True


class StubTextEmotionProvider:
    """Returns caller-supplied source scores through the mapping layer."""

    name = "stub_text_emotion"

    def __init__(
        self,
        source_scores: dict[str, float] | None = None,
        *,
        mapping_preset: str = "default",
        latency_ms: float = 0.5,
        source_model: str = "stub",
    ) -> None:
        self._source_scores = source_scores or {"neutral": 1.0}
        self._mapping_preset = mapping_preset
        self._latency_ms = latency_ms
        self._source_model = source_model

    def analyze_text(self, text: str) -> LinguisticEmotionEvidence:
        mapping = (
            CARDDIFF_SENTIMENT_MAP
            if self._mapping_preset == "cardiff_sentiment"
            else DEFAULT_LABEL_MAP
        )
        return map_source_scores(
            self._source_scores,
            mapping=mapping,
            mapping_name=self._mapping_preset,
            source_model=self._source_model,
            text_used=text,
            latency_ms=self._latency_ms,
        )


class TransformersTextEmotionProvider:
    """Local Hugging Face sequence classifier. No paid API calls."""

    name = "transformers_text_emotion"

    def __init__(self, config: TextEmotionConfig | None = None) -> None:
        self.config = config or TextEmotionConfig()
        self._pipeline: Any = None
        self._resolved_device: str | None = None

    def _resolve_device(self) -> int | str:
        if self.config.device == "cpu":
            return -1
        if self.config.device == "cuda":
            return 0
        try:
            import torch

            return 0 if torch.cuda.is_available() else -1
        except Exception:  # noqa: BLE001
            return -1

    def _load(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError(
                "transformers is not installed. Install optional deps: "
                "pip install -e './backend[linguistic]'"
            ) from exc

        device = self._resolve_device()
        self._resolved_device = "cuda" if device == 0 else "cpu"
        logger.info(
            "loading_text_emotion model=%s device=%s",
            self.config.model_name,
            self._resolved_device,
        )
        try:
            self._pipeline = pipeline(
                "text-classification",
                model=self.config.model_name,
                top_k=None,
                device=device,
                model_kwargs={"use_safetensors": True},
            )
        except Exception:
            self._pipeline = pipeline(
                "text-classification",
                model=self.config.model_name,
                top_k=None,
                device=device,
            )
        return self._pipeline

    def analyze_text(self, text: str) -> LinguisticEmotionEvidence:
        cleaned = (text or "").strip()
        if not cleaned:
            return map_source_scores(
                {"neutral": 1.0},
                mapping=self._mapping_table(),
                mapping_name=self.config.mapping_preset,
                source_model=self.config.model_name,
                text_used="",
                latency_ms=0.0,
            )

        started = perf_counter()
        clf = self._load()
        raw = clf(cleaned, truncation=True, max_length=self.config.max_length)
        # pipeline with top_k=None returns list[list[{label, score}]] or list[{label,score}]
        items = raw[0] if raw and isinstance(raw[0], list) else raw
        source_scores = {
            str(item["label"]): float(item["score"])
            for item in items
            if isinstance(item, dict) and "label" in item and "score" in item
        }
        latency_ms = (perf_counter() - started) * 1000.0
        return map_source_scores(
            source_scores,
            mapping=self._mapping_table(),
            mapping_name=self.config.mapping_preset,
            source_model=self.config.model_name,
            text_used=cleaned[:2000],
            latency_ms=latency_ms,
        )

    def _mapping_table(self) -> dict[str, dict[str, float]]:
        if self.config.mapping_preset == "cardiff_sentiment":
            return CARDDIFF_SENTIMENT_MAP
        return DEFAULT_LABEL_MAP


def build_text_emotion_provider(config: TextEmotionConfig) -> TextEmotionProvider:
    engine = config.engine.lower().strip()
    if engine in {"stub", "none", "off"} or not config.enabled:
        return StubTextEmotionProvider(mapping_preset=config.mapping_preset)
    if engine in {"transformers", "hf", "huggingface"}:
        return TransformersTextEmotionProvider(config)
    raise ValueError(f"Unknown text emotion engine: {config.engine}")
