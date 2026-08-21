"""Speaker-overlap detection — simultaneous speech preferred over broad heuristics."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
from scipy import signal

from app.domain.internals import OverlapPartial
from app.features.acoustic import _frame_signal
from app.inference.non_emotion.thresholds import NonEmotionThresholds
from app.inference.non_emotion.vad import VadResult


class OverlapDetector(Protocol):
    name: str

    def detect(
        self,
        wave: np.ndarray,
        sample_rate: int,
        vad: VadResult,
        *,
        multichannel: np.ndarray | None = None,
    ) -> tuple[OverlapPartial, dict[str, Any]]: ...


class SimultaneousOverlapDetector:
    """
    Prefer actual simultaneous activity evidence:
    1) Independent stereo channels both active
    2) Sustained high residual during speech (competing talker proxy)
    Broad spectral heuristics alone are insufficient.
    """

    name = "simultaneous_overlap_v2"

    def __init__(self, thresholds: NonEmotionThresholds | None = None) -> None:
        self.thresholds = thresholds or NonEmotionThresholds()

    def detect(
        self,
        wave: np.ndarray,
        sample_rate: int,
        vad: VadResult,
        *,
        multichannel: np.ndarray | None = None,
    ) -> tuple[OverlapPartial, dict[str, Any]]:
        thr = self.thresholds
        wave = np.asarray(wave, dtype=np.float32).reshape(-1)
        evidence: dict[str, Any] = {
            "overlap_from_emotion": False,
            "detector": self.name,
        }

        if wave.size < sample_rate // 5 or vad.speech_ratio < thr.overlap_min_active_ratio:
            evidence["overlap_score"] = 0.0
            return OverlapPartial(present=False, confidence=0.65), evidence

        channel_hit, channel_dur, channel_ev = _channel_dual_activity(
            multichannel, sample_rate, thr
        )
        evidence.update(channel_ev)

        residual_score, residual_dur, residual_ev = _residual_overlap_stats(
            wave, sample_rate, vad, thr
        )
        evidence.update(residual_ev)

        # Simultaneous-speech score: channel evidence dominates when available
        if channel_hit:
            score = max(0.75, residual_score)
            duration = max(channel_dur, residual_dur)
            evidence["overlap_source"] = "channel_dual_activity"
        else:
            score = residual_score
            duration = residual_dur
            evidence["overlap_source"] = "speech_residual"

        evidence["overlap_score"] = score
        evidence["overlap_duration_proxy"] = duration

        present = bool(
            score >= thr.overlap_score_threshold
            and duration >= thr.overlap_min_duration_seconds
            and vad.speech_ratio >= thr.overlap_min_active_ratio
        )
        # Sustained competing-energy runs can pass a slightly lower score gate
        if (
            duration >= thr.overlap_sustained_duration_seconds
            and score >= thr.overlap_sustained_score_threshold
            and vad.speech_ratio >= thr.overlap_min_active_ratio
        ):
            present = True
            evidence["overlap_sustained"] = True
        # Strong dual-channel activity can pass with slightly shorter duration
        if channel_hit and channel_dur >= thr.overlap_dual_activity_min_seconds:
            present = True
            evidence["overlap_forced_channel"] = True

        return (
            OverlapPartial(present=present, confidence=0.62 if present else 0.6),
            evidence,
        )


# Backward-compatible alias
ResidualOverlapDetector = SimultaneousOverlapDetector


def _channel_dual_activity(
    multichannel: np.ndarray | None,
    sample_rate: int,
    thr: NonEmotionThresholds,
) -> tuple[bool, float, dict[str, Any]]:
    evidence: dict[str, Any] = {"channel_overlap_available": False}
    if multichannel is None:
        return False, 0.0, evidence
    data = np.asarray(multichannel, dtype=np.float32)
    if data.ndim != 2 or data.shape[1] < 2:
        return False, 0.0, evidence

    a = data[:, 0]
    b = data[:, 1]
    a0 = a - float(a.mean())
    b0 = b - float(b.mean())
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0) + 1e-12)
    corr = float(np.dot(a0, b0) / denom) if denom > 0 else 1.0
    evidence["channel_correlation"] = corr
    evidence["channel_overlap_available"] = True
    # Duplicated stereo cannot provide dual-participant activity
    if abs(corr) > thr.overlap_channel_exclusive_corr_max:
        evidence["channel_independent"] = False
        return False, 0.0, evidence
    evidence["channel_independent"] = True

    frame = max(int(0.02 * sample_rate), 160)
    hop = max(frame // 2, 80)
    n = 1 + max(0, (min(a.size, b.size) - frame) // hop)
    if n < 4:
        return False, 0.0, evidence
    thr_a = float(np.percentile(np.abs(a), 60)) * 0.5 + 1e-4
    thr_b = float(np.percentile(np.abs(b), 60)) * 0.5 + 1e-4
    both = 0
    for i in range(n):
        sa = a[i * hop : i * hop + frame]
        sb = b[i * hop : i * hop + frame]
        if float(np.sqrt(np.mean(sa**2))) >= thr_a and float(np.sqrt(np.mean(sb**2))) >= thr_b:
            both += 1
    duration = both * (hop / float(sample_rate))
    evidence["channel_dual_activity_seconds"] = duration
    hit = duration >= thr.overlap_dual_activity_min_seconds
    return hit, duration, evidence


def _residual_overlap_stats(
    wave: np.ndarray,
    sample_rate: int,
    vad: VadResult,
    thr: NonEmotionThresholds,
) -> tuple[float, float, dict[str, Any]]:
    frame = max(512, sample_rate // 30)
    hop = max(256, frame // 2)
    frames = _frame_signal(wave, frame, hop)
    residuals: list[float] = []
    zcrs: list[float] = []
    b, a = signal.butter(2, 0.35, btype="highpass")
    silence_cut = max(vad.noise_floor_rms * 2.0, 1e-4)

    # Align coarse speech mask
    speech_mask = vad.speech_mask
    for i, row in enumerate(frames):
        rms = float(np.sqrt(np.mean(np.square(row)) + 1e-12))
        if rms < silence_cut:
            continue
        if speech_mask.size:
            idx = int(i * speech_mask.size / max(frames.shape[0], 1))
            idx = min(idx, speech_mask.size - 1)
            if not speech_mask[idx]:
                continue
        residual = signal.lfilter(b, a, row)
        resid_rms = float(np.sqrt(np.mean(np.square(residual)) + 1e-12))
        residuals.append(resid_rms / (rms + 1e-12))
        signs = np.sign(row)
        signs[signs == 0] = 1.0
        zcrs.append(float(np.mean(signs[1:] * signs[:-1] < 0)))

    if not residuals:
        return 0.0, 0.0, {"overlap_residual_score": 0.0, "overlap_duration_proxy": 0.0}

    residual_score = float(np.clip(np.mean(residuals), 0.0, 1.0))
    # Prefer upper-quartile residual so brief double-talk can still register
    residual_p75 = float(np.clip(np.percentile(residuals, 75), 0.0, 1.0))
    zcr_cv = float(np.std(zcrs) / (np.mean(zcrs) + 1e-12)) if zcrs else 0.0
    zcr_term = float(np.clip(zcr_cv / 1.0, 0.0, 1.0))
    score = float(np.clip(0.55 * residual_p75 + 0.25 * residual_score + 0.20 * zcr_term, 0.0, 1.0))

    high = sum(1 for r in residuals if r > 0.32)
    duration_proxy = high * (hop / sample_rate)
    return (
        score,
        duration_proxy,
        {
            "overlap_residual_score": residual_score,
            "overlap_residual_p75": residual_p75,
            "overlap_duration_proxy": duration_proxy,
        },
    )


def build_overlap_detector(thresholds: NonEmotionThresholds) -> OverlapDetector:
    return SimultaneousOverlapDetector(thresholds)
