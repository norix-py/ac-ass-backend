"""Linguistic analysis data models (transcript + emotion evidence)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.domain.schema import EmotionalTone


class TranscriptSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    start_seconds: float | None = None
    end_seconds: float | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class TranscriptResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = ""
    language: str | None = None
    segments: list[TranscriptSegment] = Field(default_factory=list)
    model_name: str = ""
    device: str = "cpu"
    latency_ms: float = 0.0
    engine: str = ""

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


class LinguisticEmotionEvidence(BaseModel):
    """Probability-like evidence over the contract taxonomy. Not a final prediction."""

    model_config = ConfigDict(extra="forbid")

    probabilities: dict[str, float] = Field(
        default_factory=lambda: {
            EmotionalTone.NEUTRAL.value: 1.0,
            EmotionalTone.SATISFIED.value: 0.0,
            EmotionalTone.FRUSTRATED.value: 0.0,
            EmotionalTone.UPSET.value: 0.0,
            EmotionalTone.DISTRESSED.value: 0.0,
        }
    )
    source_scores: dict[str, float] = Field(default_factory=dict)
    source_model: str = ""
    mapping_name: str = ""
    latency_ms: float = 0.0
    text_used: str = ""

    def normalized(self) -> LinguisticEmotionEvidence:
        total = sum(max(0.0, float(v)) for v in self.probabilities.values())
        if total <= 0:
            probs = {tone.value: 0.0 for tone in EmotionalTone}
            probs[EmotionalTone.NEUTRAL.value] = 1.0
        else:
            probs = {
                tone.value: float(self.probabilities.get(tone.value, 0.0)) / total
                for tone in EmotionalTone
            }
        return self.model_copy(update={"probabilities": probs})


class LinguisticAnalysisResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transcript: TranscriptResult
    emotion: LinguisticEmotionEvidence
    total_latency_ms: float = 0.0
    provider_name: str = "linguistic_v1"
    provider_version: str = "0.1.0"

    def to_debug_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
