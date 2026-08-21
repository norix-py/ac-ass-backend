from __future__ import annotations

from app.audio.models import AudioClip
from app.domain.internals import SilencePartial
from app.inference.baseline_v1.thresholds import BaselineThresholds
from app.inference.evidence import InternalEvidence


class BaselineSilenceComponent:
    name = "baseline_v1_silence"

    def __init__(self, thresholds: BaselineThresholds | None = None) -> None:
        self.thresholds = thresholds or BaselineThresholds()

    def predict(self, clip: AudioClip, evidence: InternalEvidence) -> SilencePartial:
        thr = self.thresholds
        present = evidence.longest_silence_seconds >= thr.long_silence_seconds
        # Very short clips: only flag if the gap is meaningful relative to duration.
        if clip.duration_seconds < thr.long_silence_seconds and present:
            present = evidence.longest_silence_seconds >= max(0.5, 0.5 * clip.duration_seconds)

        confidence = 0.8 if present else 0.75
        evidence.component_scores["long_silence"] = 1.0 if present else 0.0
        return SilencePartial(
            present=present,
            longest_gap_seconds=evidence.longest_silence_seconds,
            confidence=confidence,
        )
