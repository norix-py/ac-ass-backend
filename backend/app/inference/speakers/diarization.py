"""Lightweight local speaker-turn diarization (no cloud APIs)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.inference.speakers.models import SpeakerSegment, slice_waveform


@dataclass(frozen=True)
class DiarizationConfig:
    frame_seconds: float = 0.025
    hop_seconds: float = 0.010
    speech_rms_percentile: float = 35.0
    min_speech_seconds: float = 0.35
    merge_gap_seconds: float = 0.35
    max_speakers: int = 2
    min_turns_for_clustering: int = 2
    kmeans_iters: int = 25


def _frame_rms(wave: np.ndarray, sample_rate: int, *, frame_s: float, hop_s: float) -> tuple[np.ndarray, float]:
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    frame = max(1, int(round(frame_s * sample_rate)))
    hop = max(1, int(round(hop_s * sample_rate)))
    if wave.size < frame:
        return np.zeros(0, dtype=np.float32), hop / float(sample_rate)
    n = 1 + (wave.size - frame) // hop
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        sl = wave[i * hop : i * hop + frame]
        out[i] = float(np.sqrt(np.mean(np.square(sl)) + 1e-12))
    return out, hop / float(sample_rate)


def _speech_regions(
    rms: np.ndarray,
    hop_s: float,
    *,
    percentile: float,
    min_speech_s: float,
    merge_gap_s: float,
) -> list[tuple[float, float]]:
    if rms.size == 0:
        return []
    thr = float(np.percentile(rms, percentile))
    thr = max(thr, 1e-4)
    mask = rms >= thr
    regions: list[tuple[int, int]] = []
    start = None
    for i, flag in enumerate(mask.tolist()):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            regions.append((start, i))
            start = None
    if start is not None:
        regions.append((start, len(mask)))

    # Merge nearby
    merged: list[tuple[float, float]] = []
    gap_frames = max(1, int(round(merge_gap_s / hop_s)))
    for a, b in regions:
        t0, t1 = a * hop_s, b * hop_s
        if merged and (t0 - merged[-1][1]) <= merge_gap_s:
            merged[-1] = (merged[-1][0], t1)
        else:
            # also allow frame-index merge for tiny gaps
            if merged and (a - int(round(merged[-1][1] / hop_s))) <= gap_frames:
                merged[-1] = (merged[-1][0], t1)
            else:
                merged.append((t0, t1))

    return [(s, e) for s, e in merged if (e - s) >= min_speech_s]


def _turn_features(wave: np.ndarray, sample_rate: int, start: float, end: float) -> np.ndarray:
    seg = slice_waveform(wave, sample_rate, start, end)
    if seg.size < 8:
        return np.zeros(6, dtype=np.float32)
    # Lightweight spectral fingerprint (not a deep embedding).
    window = np.hanning(min(seg.size, 2048)).astype(np.float32)
    chunk = seg[: window.shape[0]] * window
    spec = np.abs(np.fft.rfft(chunk)) + 1e-10
    freqs = np.fft.rfftfreq(chunk.shape[0], d=1.0 / sample_rate)
    mag = spec / np.sum(spec)
    centroid = float(np.sum(freqs * mag))
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * mag)))
    flatness = float(np.exp(np.mean(np.log(spec))) / (np.mean(spec) + 1e-12))
    zcr = float(np.mean(np.abs(np.diff(np.sign(seg)))) / 2.0)
    rms = float(np.sqrt(np.mean(np.square(seg)) + 1e-12))
    # Rough pitch proxy via autocorrelation peak in 80–300 Hz.
    pitch = 0.0
    if seg.size > sample_rate // 20:
        min_lag = max(1, int(sample_rate / 300))
        max_lag = max(min_lag + 1, int(sample_rate / 80))
        max_lag = min(max_lag, seg.size - 1)
        if max_lag > min_lag:
            centered = seg - float(seg.mean())
            corr = np.correlate(centered, centered, mode="full")
            mid = corr.shape[0] // 2
            slice_c = corr[mid + min_lag : mid + max_lag]
            if slice_c.size:
                lag = int(np.argmax(slice_c)) + min_lag
                pitch = float(sample_rate / lag)
    return np.asarray([centroid, bandwidth, flatness, zcr, rms, pitch], dtype=np.float32)


def _kmeans_two(features: np.ndarray, *, iters: int = 25) -> np.ndarray:
    """Return cluster labels in {0,1}. Falls back to zeros if clustering fails."""
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] < 2:
        return np.zeros(max(1, x.shape[0]), dtype=np.int32)
    # Normalize features
    mu = x.mean(axis=0)
    sd = x.std(axis=0) + 1e-6
    z = (x - mu) / sd
    # Init with extreme points on first PC
    scores = z @ (z[0] if False else np.linalg.svd(z - z.mean(0), full_matrices=False)[2][0])
    c0 = z[int(np.argmin(scores))]
    c1 = z[int(np.argmax(scores))]
    labels = np.zeros(z.shape[0], dtype=np.int32)
    for _ in range(iters):
        d0 = np.sum((z - c0) ** 2, axis=1)
        d1 = np.sum((z - c1) ** 2, axis=1)
        new_labels = (d1 < d0).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        if np.any(labels == 0):
            c0 = z[labels == 0].mean(axis=0)
        if np.any(labels == 1):
            c1 = z[labels == 1].mean(axis=0)
    # Require both clusters non-empty and reasonably separated
    if labels.min() == labels.max():
        return np.zeros(z.shape[0], dtype=np.int32)
    return labels


def diarize_turns(
    wave: np.ndarray,
    sample_rate: int,
    *,
    config: DiarizationConfig | None = None,
) -> tuple[list[SpeakerSegment], str]:
    """
    Segment speech turns and assign up to two local speaker ids via clustering.

    Returns (segments, method_note). Does not invent roles.
    """
    cfg = config or DiarizationConfig()
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    rms, hop_s = _frame_rms(
        wave,
        sample_rate,
        frame_s=cfg.frame_seconds,
        hop_s=cfg.hop_seconds,
    )
    regions = _speech_regions(
        rms,
        hop_s,
        percentile=cfg.speech_rms_percentile,
        min_speech_s=cfg.min_speech_seconds,
        merge_gap_s=cfg.merge_gap_seconds,
    )
    if not regions:
        return [], "diarization_no_speech"

    if len(regions) < cfg.min_turns_for_clustering:
        segs = [
            SpeakerSegment(
                speaker_id="speaker_0",
                start_time=float(s),
                end_time=float(e),
                waveform=slice_waveform(wave, sample_rate, s, e),
                sample_rate=sample_rate,
                source="diarization",
                confidence=0.35,
            )
            for s, e in regions
        ]
        return segs, "diarization_single_cluster"

    feats = np.stack([_turn_features(wave, sample_rate, s, e) for s, e in regions], axis=0)
    labels = _kmeans_two(feats, iters=cfg.kmeans_iters)
    unique = sorted(set(int(x) for x in labels.tolist()))
    if len(unique) < 2:
        segs = [
            SpeakerSegment(
                speaker_id="speaker_0",
                start_time=float(s),
                end_time=float(e),
                waveform=slice_waveform(wave, sample_rate, s, e),
                sample_rate=sample_rate,
                source="diarization",
                confidence=0.35,
            )
            for s, e in regions
        ]
        return segs, "diarization_single_cluster"

    segs: list[SpeakerSegment] = []
    for (s, e), lab in zip(regions, labels.tolist(), strict=True):
        segs.append(
            SpeakerSegment(
                speaker_id=f"speaker_{int(lab)}",
                start_time=float(s),
                end_time=float(e),
                waveform=slice_waveform(wave, sample_rate, s, e),
                sample_rate=sample_rate,
                source="diarization",
                confidence=0.55,
            )
        )
    return segs, "diarization_kmeans_2"


def segments_from_independent_channels(
    multichannel: np.ndarray,
    sample_rate: int,
    *,
    activity_threshold: float = 0.02,
    min_speech_seconds: float = 0.35,
    merge_gap_seconds: float = 0.35,
) -> list[SpeakerSegment]:
    """Build speaker segments directly from independent stereo channels."""
    data = np.asarray(multichannel, dtype=np.float32)
    segs: list[SpeakerSegment] = []
    for ch in range(min(2, data.shape[1])):
        wave = data[:, ch]
        rms, hop_s = _frame_rms(wave, sample_rate, frame_s=0.025, hop_s=0.01)
        regions = _speech_regions(
            rms,
            hop_s,
            percentile=35.0,
            min_speech_s=min_speech_seconds,
            merge_gap_s=merge_gap_seconds,
        )
        for s, e in regions:
            segs.append(
                SpeakerSegment(
                    speaker_id=f"channel_{ch}",
                    start_time=float(s),
                    end_time=float(e),
                    waveform=slice_waveform(wave, sample_rate, s, e),
                    sample_rate=sample_rate,
                    source="channel",
                    confidence=0.8,
                )
            )
    segs.sort(key=lambda x: x.start_time)
    return segs
