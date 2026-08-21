"""Local wav2vec2 / HuBERT speech-emotion engines behind a narrow protocol."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from app.audio.models import AudioSegment

logger = logging.getLogger("autoace.acoustic_ser")


@dataclass(frozen=True)
class AcousticSerConfig:
    enabled: bool = False
    engine: str = "transformers"  # transformers | stub
    model_name: str = "superb/wav2vec2-base-superb-er"
    device: str = "auto"  # auto | cpu | cuda
    mapping_preset: str = "superb_er"  # superb_er | ravdess_like
    max_segment_seconds: float = 30.0
    # Aggregation knobs
    duration_power: float = 0.7
    escalation_boost: float = 2.5
    escalation_threshold: float = 0.35
    max_segment_weight_fraction: float = 0.45
    min_segment_seconds: float = 0.25


class AcousticSerEngine(Protocol):
    name: str

    def predict_native(self, segment: AudioSegment) -> dict[str, float]:
        """Return native-label → score map (internal only)."""
        ...


class StubAcousticSerEngine:
    """Deterministic engine for unit tests — no model download."""

    name = "stub_acoustic_ser"

    def __init__(self, native_scores: dict[str, float] | None = None) -> None:
        self._native_scores = native_scores or {"neu": 1.0}

    def predict_native(self, segment: AudioSegment) -> dict[str, float]:
        return dict(self._native_scores)


class ScriptedAcousticSerEngine:
    """Return different native scores per segment index (aggregation tests)."""

    name = "scripted_acoustic_ser"

    def __init__(self, by_index: dict[int, dict[str, float]]) -> None:
        self._by_index = by_index

    def predict_native(self, segment: AudioSegment) -> dict[str, float]:
        return dict(self._by_index.get(segment.segment_index, {"neu": 1.0}))


class TransformersAcousticSerEngine:
    """Hugging Face audio-classification SER. Local weights only."""

    name = "transformers_acoustic_ser"

    def __init__(self, config: AcousticSerConfig | None = None) -> None:
        self.config = config or AcousticSerConfig()
        self._model: Any = None
        self._processor: Any = None
        self._id2label: dict[int, str] = {}
        self._resolved_device: str = "cpu"

    def _resolve_torch_device(self) -> str:
        if self.config.device == "cpu":
            return "cpu"
        if self.config.device == "cuda":
            return "cuda"
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001
            return "cpu"

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
        except ImportError as exc:
            raise RuntimeError(
                "transformers/torch not installed. "
                "pip install -e './backend[linguistic]'"
            ) from exc

        device = self._resolve_torch_device()
        self._resolved_device = device
        logger.info("loading_acoustic_ser model=%s device=%s", self.config.model_name, device)
        self._processor = AutoFeatureExtractor.from_pretrained(self.config.model_name)
        # Prefer safetensors so torch<2.6 hosts (e.g. macOS x86_64 wheels) can load.
        try:
            self._model = AutoModelForAudioClassification.from_pretrained(
                self.config.model_name,
                use_safetensors=True,
            )
        except Exception:
            self._model = AutoModelForAudioClassification.from_pretrained(self.config.model_name)
        self._model.to(device)
        self._model.eval()
        config = self._model.config
        self._id2label = {int(k): str(v) for k, v in getattr(config, "id2label", {}).items()}

    @property
    def device(self) -> str:
        return self._resolved_device

    def predict_native(self, segment: AudioSegment) -> dict[str, float]:
        import torch

        self._load()
        assert self._model is not None and self._processor is not None
        wave = segment.as_float32()
        sr = segment.sample_rate
        target_sr = int(getattr(self._processor, "sampling_rate", 16000) or 16000)
        if sr != target_sr:
            # Simple resample via numpy linspace (segment already near 16k in our pipeline).
            duration = wave.shape[0] / float(sr)
            new_n = max(1, int(duration * target_sr))
            wave = np.interp(
                np.linspace(0, wave.shape[0] - 1, new_n),
                np.arange(wave.shape[0]),
                wave,
            ).astype(np.float32)

        inputs = self._processor(
            wave,
            sampling_rate=target_sr,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self._resolved_device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self._model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()

        scores: dict[str, float] = {}
        for idx, value in enumerate(probs.tolist()):
            label = self._id2label.get(idx, str(idx))
            scores[str(label)] = float(value)
        return scores


def build_acoustic_ser_engine(config: AcousticSerConfig) -> AcousticSerEngine:
    engine = config.engine.lower().strip()
    if engine in {"stub", "none", "off"} or not config.enabled:
        return StubAcousticSerEngine()
    if engine in {"transformers", "hf", "huggingface"}:
        return TransformersAcousticSerEngine(config)
    raise ValueError(f"Unknown acoustic SER engine: {config.engine}")
