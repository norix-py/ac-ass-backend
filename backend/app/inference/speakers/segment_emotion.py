"""Per-segment prosody emotion from retained speaker waveforms."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from app.domain.schema import EmotionalTone
from app.features.acoustic import FeatureConfig
from app.inference.baseline_v1.features import _prosody
from app.inference.baseline_v1.thresholds import BaselineThresholds
from app.inference.speakers.models import SpeakerSegment, empty_tone_probs, slice_waveform


def prosody_distribution_from_waveform(
    wave: np.ndarray,
    sample_rate: int,
    *,
    thresholds: BaselineThresholds | None = None,
    feature_config: FeatureConfig | None = None,
) -> dict[str, float]:
    """
    Conservative tone distribution from relative prosody on one turn.

    Absolute loudness is never used as a tone driver.
    """
    thr = thresholds or BaselineThresholds()
    cfg = feature_config or FeatureConfig()
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    if wave.size < max(256, cfg.frame_length // 2):
        probs = empty_tone_probs()
        probs[EmotionalTone.NEUTRAL.value] = 1.0
        return probs

    prosody = _prosody(wave, sample_rate, cfg)
    cues = [
        prosody.energy_cv >= thr.prosody_energy_cv_cue,
        prosody.pitch_proxy_cv >= thr.prosody_pitch_cv_cue,
        prosody.zcr_cv >= thr.prosody_zcr_cv_cue,
        prosody.speaking_rate_proxy >= thr.prosody_speaking_rate_cue,
    ]
    cue_count = sum(1 for c in cues if c)
    range_term = min(1.0, max(0.0, prosody.energy_range_db / 25.0))
    score = min(1.0, 0.22 * cue_count + 0.25 * range_term + 0.15 * min(1.0, prosody.energy_cv))

    if score >= thr.tone_non_neutral_score and cue_count >= 2:
        return {
            EmotionalTone.NEUTRAL.value: 0.35,
            EmotionalTone.FRUSTRATED.value: 0.45,
            EmotionalTone.SATISFIED.value: 0.05,
            EmotionalTone.UPSET.value: 0.10,
            EmotionalTone.DISTRESSED.value: 0.05,
        }
    return {
        EmotionalTone.NEUTRAL.value: 0.75,
        EmotionalTone.SATISFIED.value: 0.05,
        EmotionalTone.FRUSTRATED.value: 0.10,
        EmotionalTone.UPSET.value: 0.05,
        EmotionalTone.DISTRESSED.value: 0.05,
    }


def score_segments_with_prosody(
    segments: list[SpeakerSegment],
    *,
    fallback_wave: np.ndarray | None = None,
    sample_rate: int,
    thresholds: BaselineThresholds | None = None,
    feature_config: FeatureConfig | None = None,
) -> list[SpeakerSegment]:
    """Attach per-segment emotion_evidence.probabilities from local prosody."""
    out: list[SpeakerSegment] = []
    for seg in segments:
        wave = seg.waveform
        sr = int(seg.sample_rate or sample_rate)
        if wave is None and fallback_wave is not None:
            wave = slice_waveform(fallback_wave, sample_rate, seg.start_time, seg.end_time)
            sr = sample_rate
        if wave is None:
            probs = empty_tone_probs()
            probs[EmotionalTone.NEUTRAL.value] = 1.0
            source = "missing_waveform"
        else:
            probs = prosody_distribution_from_waveform(
                np.asarray(wave, dtype=np.float32),
                sr,
                thresholds=thresholds,
                feature_config=feature_config,
            )
            source = "segment_prosody"
        out.append(
            seg.model_copy(
                update={
                    "emotion_evidence": {
                        **dict(seg.emotion_evidence or {}),
                        "probabilities": probs,
                        "source": source,
                    },
                    "waveform": wave if seg.waveform is None else seg.waveform,
                    "sample_rate": sr,
                }
            )
        )
    return out


def attach_transcripts_by_overlap(
    segments: list[SpeakerSegment],
    transcript_segments: list[Mapping],
    *,
    min_overlap_seconds: float = 0.15,
) -> list[SpeakerSegment]:
    """Assign ASR text to speaker turns by maximum temporal overlap."""
    if not transcript_segments:
        return segments
    parsed: list[tuple[float, float, str]] = []
    for row in transcript_segments:
        if not isinstance(row, Mapping):
            continue
        text = str(row.get("text") or "").strip()
        if not text:
            continue
        start = row.get("start_seconds")
        end = row.get("end_seconds")
        if start is None or end is None:
            continue
        parsed.append((float(start), float(end), text))
    if not parsed:
        return segments

    out: list[SpeakerSegment] = []
    for seg in segments:
        best_text = ""
        best_overlap = 0.0
        pieces: list[str] = []
        for t0, t1, text in parsed:
            overlap = max(0.0, min(seg.end_time, t1) - max(seg.start_time, t0))
            if overlap >= min_overlap_seconds:
                pieces.append(text)
            if overlap > best_overlap:
                best_overlap = overlap
                best_text = text
        joined = " ".join(pieces).strip() if pieces else best_text
        out.append(seg.model_copy(update={"transcript": joined}))
    return out


def overlap_seconds(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def filter_timed_rows_to_speaker(
    rows: list[Mapping],
    segments: list[SpeakerSegment],
    *,
    speaker_id: str | None,
    start_key: str = "start_seconds",
    end_key: str = "end_seconds",
    min_overlap_ratio: float = 0.35,
) -> list[Mapping]:
    """Keep timed evidence rows that primarily overlap the given speaker."""
    if not speaker_id or not segments:
        return list(rows)
    targets = [s for s in segments if s.speaker_id == speaker_id]
    if not targets:
        return list(rows)
    kept: list[Mapping] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        try:
            s0 = float(row.get(start_key, 0.0))
            s1 = float(row.get(end_key, 0.0))
        except (TypeError, ValueError):
            continue
        dur = max(1e-6, s1 - s0)
        overlap = sum(overlap_seconds(s0, s1, t.start_time, t.end_time) for t in targets)
        if (overlap / dur) >= min_overlap_ratio:
            kept.append(row)
    return kept
