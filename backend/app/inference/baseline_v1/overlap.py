from __future__ import annotations

from app.audio.models import AudioClip
from app.domain.internals import OverlapPartial
from app.inference.baseline_v1.thresholds import BaselineThresholds
from app.inference.evidence import InternalEvidence


class BaselineOverlapComponent:
    name = "baseline_v1_overlap"

    def __init__(self, thresholds: BaselineThresholds | None = None) -> None:
        self.thresholds = thresholds or BaselineThresholds()

    def predict(self, clip: AudioClip, evidence: InternalEvidence) -> OverlapPartial:
        thr = self.thresholds
        active_ok = evidence.prosody.active_ratio >= thr.overlap_min_active_ratio
        present = bool(active_ok and evidence.overlap_score >= thr.overlap_score_threshold)
        confidence = 0.55 if present else 0.6
        evidence.component_scores["speaker_overlap"] = evidence.overlap_score
        return OverlapPartial(present=present, confidence=confidence)
