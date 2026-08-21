"""Clean inference contracts. Implementations are swappable without touching the API."""

from __future__ import annotations

from typing import Any, Protocol

from app.audio.models import AudioClip
from app.domain.internals import (
    EmotionPartial,
    NoisePartial,
    OverlapPartial,
    QualityPartial,
    SilencePartial,
)
from app.domain.schema import PredictionResult
from app.inference.evidence import InternalEvidence


class FeatureExtractor(Protocol):
    name: str

    def extract(self, clip: AudioClip) -> InternalEvidence: ...


class PredictionComponent(Protocol):
    """One logical head (noise, quality, silence, overlap, emotion)."""

    name: str

    def predict(self, clip: AudioClip, evidence: InternalEvidence) -> Any: ...


class NoiseComponent(PredictionComponent, Protocol):
    def predict(self, clip: AudioClip, evidence: InternalEvidence) -> NoisePartial: ...


class QualityComponent(PredictionComponent, Protocol):
    def predict(self, clip: AudioClip, evidence: InternalEvidence) -> QualityPartial: ...


class SilenceComponent(PredictionComponent, Protocol):
    def predict(self, clip: AudioClip, evidence: InternalEvidence) -> SilencePartial: ...


class OverlapComponent(PredictionComponent, Protocol):
    def predict(self, clip: AudioClip, evidence: InternalEvidence) -> OverlapPartial: ...


class EmotionComponent(PredictionComponent, Protocol):
    def predict(self, clip: AudioClip, evidence: InternalEvidence) -> EmotionPartial: ...


class TranscriptionProvider(Protocol):
    name: str

    def transcribe(self, clip: AudioClip) -> Any: ...


class TextEmotionProvider(Protocol):
    name: str

    def analyze_text(self, text: str) -> Any: ...


class LinguisticAnalysisProvider(Protocol):
    name: str
    version: str

    def analyze(self, clip: AudioClip) -> Any: ...


class AcousticSerProvider(Protocol):
    name: str
    version: str

    def analyze(self, clip: AudioClip) -> Any: ...


class InferenceProvider(Protocol):
    """Full pipeline provider. Future pretrained models implement the same contract."""

    name: str
    version: str

    def analyze(
        self,
        clip: AudioClip,
        *,
        include_evidence: bool = False,
    ) -> tuple[PredictionResult, InternalEvidence | None]: ...
