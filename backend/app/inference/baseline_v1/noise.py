from __future__ import annotations

from app.audio.models import AudioClip
from app.domain.internals import NoisePartial
from app.domain.schema import BackgroundNoiseSeverity
from app.inference.baseline_v1.thresholds import BaselineThresholds
from app.inference.evidence import InternalEvidence


class BaselineNoiseComponent:
    name = "baseline_v1_noise"

    def __init__(self, thresholds: BaselineThresholds | None = None) -> None:
        self.thresholds = thresholds or BaselineThresholds()

    def predict(self, clip: AudioClip, evidence: InternalEvidence) -> NoisePartial:
        thr = self.thresholds
        # Meaningful noise needs a low SNR *and* broadband/flatness support.
        # Continuous tones have near-zero frame-SNR estimates but low flatness —
        # they must not be labeled as background noise. Poor quality ≠ noise.
        low_snr = evidence.snr_db < thr.noise_snr_present_db
        flat = evidence.spectral_flatness >= thr.noise_flatness_present
        has_energy = evidence.rms_energy > thr.silence_frame_rms * 0.5
        present = bool(has_energy and low_snr and flat)
        if not present:
            evidence.component_scores["noise_presence"] = 0.0
            return NoisePartial(
                present=False,
                noise_type="",
                severity=BackgroundNoiseSeverity.NONE,
                confidence=0.7 if evidence.snr_db >= thr.noise_snr_present_db else 0.55,
            )

        if evidence.snr_db < thr.noise_severity_high_snr_db:
            severity = BackgroundNoiseSeverity.HIGH
            score = 0.9
        elif evidence.snr_db < thr.noise_severity_medium_snr_db:
            severity = BackgroundNoiseSeverity.MEDIUM
            score = 0.75
        else:
            severity = BackgroundNoiseSeverity.LOW
            score = 0.6

        evidence.component_scores["noise_presence"] = score
        evidence.component_scores["noise_severity"] = score
        return NoisePartial(
            present=True,
            noise_type=thr.noise_type_default,
            severity=severity,
            confidence=score,
        )
