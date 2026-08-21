from typing import Protocol

from app.domain.internals import (
    EmotionPartial,
    NoisePartial,
    OverlapPartial,
    QualityPartial,
    SilencePartial,
)
from app.exceptions import NotImplementedFeatureError


class EmotionAnalyzer(Protocol):
    name: str

    def analyze(self, original_filename: str) -> EmotionPartial: ...


class NoiseAnalyzer(Protocol):
    name: str

    def analyze(self, original_filename: str) -> NoisePartial: ...


class QualityAnalyzer(Protocol):
    name: str

    def analyze(self, original_filename: str) -> QualityPartial: ...


class OverlapDetector(Protocol):
    name: str

    def detect(self, original_filename: str) -> OverlapPartial: ...


class SilenceDetector(Protocol):
    name: str

    def detect(self, original_filename: str) -> SilencePartial: ...


class UnimplementedProvider:
    """Placeholder behind the provider interface. No inference in this phase."""

    name = "unimplemented"

    def analyze(self, original_filename: str) -> None:
        raise NotImplementedFeatureError(
            f"Inference provider is not implemented yet (file={original_filename})."
        )

    def detect(self, original_filename: str) -> None:
        raise NotImplementedFeatureError(
            f"Inference provider is not implemented yet (file={original_filename})."
        )
