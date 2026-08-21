"""Long-silence / dead-air detection with contiguous-gap + context rules."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.domain.internals import SilencePartial
from app.features.acoustic import _frame_signal
from app.inference.non_emotion.thresholds import NonEmotionThresholds
from app.inference.non_emotion.vad import VadResult


def analyze_long_silence(
    vad: VadResult,
    duration_seconds: float,
    *,
    thresholds: NonEmotionThresholds | None = None,
    wave: np.ndarray | None = None,
    sample_rate: int | None = None,
) -> tuple[SilencePartial, dict[str, Any]]:
    """
    Flag abnormal contiguous dead-air only.

    Ordinary turn-taking pauses must not count. Many short pauses must not sum
    into a positive long_silence decision — only the longest contiguous dead-air
    interval is considered, with absolute/relative thresholds and edge context.
    """
    thr = thresholds or NonEmotionThresholds()
    hop_s = float(vad.frame_hop_seconds) if vad.frame_hop_seconds > 0 else 0.01

    intervals = _nonspeech_intervals(vad.speech_mask, hop_s)
    # Optionally tighten to true dead-air (near noise floor), not just VAD nonspeech
    if wave is not None and sample_rate is not None and intervals:
        intervals = _filter_dead_air_intervals(
            wave,
            sample_rate,
            intervals,
            noise_floor=float(vad.noise_floor_rms),
            factor=thr.silence_dead_air_rms_factor,
        )

    edge = thr.silence_ignore_edge_seconds
    mid_intervals = [
        (s, e)
        for s, e in intervals
        if e - s >= thr.silence_conversational_pause_seconds * 0.5
        and s >= edge
        and e <= max(duration_seconds - edge, edge)
    ]
    # If call is short, still consider mid-body gaps with a smaller edge
    if not mid_intervals and duration_seconds < thr.silence_min_call_seconds:
        mid_intervals = intervals

    longest = max((e - s for s, e in mid_intervals), default=0.0)
    # Also track raw longest for evidence (including edges)
    longest_raw = max((e - s for s, e in intervals), default=float(vad.longest_nonspeech_seconds))

    evidence: dict[str, Any] = {
        "longest_nonspeech_seconds": round(longest_raw, 4),
        "longest_mid_call_dead_air_seconds": round(longest, 4),
        "silence_from_emotion": False,
        "call_duration_seconds": duration_seconds,
        "n_dead_air_intervals": len(intervals),
        "n_mid_call_intervals": len(mid_intervals),
        "ignore_edge_seconds": edge,
        "silence_gaps_sample": [
            {"start": round(s, 3), "end": round(e, 3), "dur": round(e - s, 3)}
            for s, e in sorted(mid_intervals, key=lambda se: -(se[1] - se[0]))[:12]
        ],
    }

    # Ordinary conversational pauses
    if longest < thr.silence_conversational_pause_seconds:
        evidence["long_silence_present"] = False
        evidence["silence_rule"] = "below_conversational_pause"
        return (
            SilencePartial(present=False, longest_gap_seconds=longest, confidence=0.82),
            evidence,
        )

    absolute_hit = longest >= thr.silence_absolute_seconds
    relative_hit = (
        duration_seconds >= thr.silence_min_call_seconds
        and longest >= thr.silence_relative_fraction * duration_seconds
    )
    gap_durs = [e - s for s, e in mid_intervals]
    median_gap = float(np.median(gap_durs)) if gap_durs else 0.0
    outlier_hit = bool(
        len(gap_durs) >= 3
        and median_gap > 0
        and longest >= thr.silence_outlier_vs_median * median_gap
        and longest >= thr.silence_conversational_pause_seconds
    )
    evidence["median_mid_call_gap_seconds"] = round(median_gap, 4)
    evidence["outlier_hit"] = outlier_hit

    if duration_seconds < thr.silence_min_call_seconds:
        present = absolute_hit and longest >= max(
            thr.silence_absolute_seconds, 0.35 * duration_seconds
        )
        evidence["silence_rule"] = "short_call_absolute"
    else:
        # Long calls: absolute alone is not enough unless the gap is also an outlier
        # versus typical turn pauses (or relative fraction of the call).
        present = bool(relative_hit or (absolute_hit and outlier_hit) or (absolute_hit and len(gap_durs) < 3))
        evidence["silence_rule"] = "relative_or_absolute_outlier"

    evidence["long_silence_present"] = present
    evidence["absolute_hit"] = absolute_hit
    evidence["relative_hit"] = relative_hit
    return (
        SilencePartial(present=present, longest_gap_seconds=longest, confidence=0.84 if present else 0.78),
        evidence,
    )


def _nonspeech_intervals(speech_mask: np.ndarray, hop_s: float) -> list[tuple[float, float]]:
    if speech_mask.size == 0:
        return []
    intervals: list[tuple[float, float]] = []
    i = 0
    n = int(speech_mask.size)
    while i < n:
        if speech_mask[i]:
            i += 1
            continue
        j = i
        while j < n and not speech_mask[j]:
            j += 1
        intervals.append((i * hop_s, j * hop_s))
        i = j
    return intervals


def _filter_dead_air_intervals(
    wave: np.ndarray,
    sample_rate: int,
    intervals: list[tuple[float, float]],
    *,
    noise_floor: float,
    factor: float,
) -> list[tuple[float, float]]:
    """Keep intervals whose mean RMS stays near the noise floor (true dead air)."""
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    cut = max(noise_floor * factor, 1e-4)
    kept: list[tuple[float, float]] = []
    for s, e in intervals:
        i0 = max(0, int(s * sample_rate))
        i1 = min(wave.size, int(e * sample_rate))
        if i1 <= i0:
            continue
        seg = wave[i0:i1]
        rms = float(np.sqrt(np.mean(np.square(seg)) + 1e-12))
        if rms <= cut:
            kept.append((s, e))
    return kept
