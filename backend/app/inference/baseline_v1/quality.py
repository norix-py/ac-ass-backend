from __future__ import annotations

from app.audio.models import AudioClip
from app.domain.internals import QualityPartial
from app.domain.schema import AudioQuality
from app.inference.baseline_v1.thresholds import BaselineThresholds
from app.inference.evidence import InternalEvidence


class BaselineQualityComponent:
    name = "baseline_v1_quality"

    def __init__(self, thresholds: BaselineThresholds | None = None) -> None:
        self.thresholds = thresholds or BaselineThresholds()

    def predict(self, clip: AudioClip, evidence: InternalEvidence) -> QualityPartial:
        thr = self.thresholds
        reasons: list[str] = []
        severe = False
        slight = False

        if evidence.clipping_ratio >= thr.quality_clipping_severe:
            severe = True
            reasons.append("clipping")
        elif evidence.clipping_ratio >= thr.quality_clipping_slight:
            slight = True
            reasons.append("mild_clipping")

        if evidence.discontinuity_rate >= thr.quality_discontinuity_severe:
            severe = True
            reasons.append("dropouts")
        elif evidence.discontinuity_rate >= thr.quality_discontinuity_slight:
            slight = True
            reasons.append("discontinuities")

        if (
            evidence.bandwidth_ratio <= thr.quality_bandwidth_ratio_muffled
            and evidence.rms_energy > thr.silence_frame_rms
            and evidence.spectral_flatness >= 0.15
        ):
            slight = True
            reasons.append("narrow_bandwidth")
        if evidence.rms_energy > 0 and evidence.rms_energy < thr.quality_low_rms and evidence.silence_ratio < 0.95:
            slight = True
            reasons.append("very_low_level")

        # Quality is independent of emotional tone and of "noise present".
        if severe:
            quality = AudioQuality.SEVERELY_IMPAIRED
            confidence = 0.8
            score = 0.2
        elif slight:
            quality = AudioQuality.SLIGHTLY_IMPAIRED
            confidence = 0.7
            score = 0.55
        else:
            quality = AudioQuality.CLEAR
            confidence = 0.75
            score = 0.85

        evidence.component_scores["audio_quality"] = score
        return QualityPartial(quality=quality, reasons=reasons, confidence=confidence)
