"""Extended deterministic features for Baseline V1 evidence."""

from __future__ import annotations

import numpy as np
from scipy import signal

from app.audio.models import AudioClip
from app.features.acoustic import FeatureConfig, extract_acoustic_features, _frame_signal
from app.inference.evidence import InternalEvidence, ProsodyEvidence
from app.inference.interfaces import FeatureExtractor


class BaselineFeatureExtractor:
    name = "baseline_v1_features"

    def __init__(self, config: FeatureConfig | None = None) -> None:
        self.config = config or FeatureConfig()

    def extract(self, clip: AudioClip) -> InternalEvidence:
        wave = clip.as_float32()
        sr = clip.sample_rate
        base = extract_acoustic_features(wave, sr, config=self.config)
        clipping = _clipping_ratio(wave)
        bandwidth_ratio = float(base.spectral_rolloff / max(sr / 2.0, 1.0))
        discontinuity = _discontinuity_rate(wave, sr, self.config)
        longest_silence = _longest_silence_seconds(wave, sr, self.config.silence_rms_threshold)
        prosody = _prosody(wave, sr, self.config)
        overlap_score = _overlap_score(wave, sr, self.config, prosody)

        return InternalEvidence(
            snr_db=base.estimated_snr_db,
            clipping_ratio=clipping,
            silence_ratio=base.silence_ratio,
            longest_silence_seconds=longest_silence,
            rms_energy=base.rms_energy,
            peak=base.peak,
            crest_factor=base.crest_factor,
            zero_crossing_rate=base.zero_crossing_rate,
            spectral_centroid=base.spectral_centroid,
            spectral_bandwidth=base.spectral_bandwidth,
            spectral_rolloff=base.spectral_rolloff,
            spectral_flatness=base.spectral_flatness,
            bandwidth_ratio=bandwidth_ratio,
            discontinuity_rate=discontinuity,
            overlap_score=overlap_score,
            prosody=prosody,
            provider_name="",
            provider_version="",
        )


def _clipping_ratio(wave: np.ndarray, threshold: float = 0.99) -> float:
    if wave.size == 0:
        return 0.0
    return float(np.mean(np.abs(wave) >= threshold))


def _discontinuity_rate(wave: np.ndarray, sample_rate: int, config: FeatureConfig) -> float:
    """Fraction of active-frame energy jumps suggestive of dropouts / packet loss.

    Transitions into or out of silence (speech bursts) are ignored so natural
    amplitude envelopes are not treated as impairments.
    """
    frame = max(256, config.frame_length // 2)
    hop = max(128, config.hop_length // 2)
    if wave.size < frame * 2:
        return 0.0
    frames = _frame_signal(wave, frame, hop)
    rms = np.sqrt(np.mean(np.square(frames), axis=1) + config.eps)
    if rms.size < 2:
        return 0.0
    active = rms >= config.silence_rms_threshold
    ratio = (rms[1:] + config.eps) / (rms[:-1] + config.eps)
    both_active = active[1:] & active[:-1]
    jumps = both_active & ((ratio > 8.0) | (ratio < 0.125))
    denom = max(int(np.count_nonzero(both_active)), 1)
    return float(np.count_nonzero(jumps) / denom)

def _longest_silence_seconds(wave: np.ndarray, sample_rate: int, threshold: float) -> float:
    frame = max(int(0.02 * sample_rate), 64)
    hop = max(frame // 2, 32)
    if wave.size < frame:
        rms = float(np.sqrt(np.mean(np.square(wave)) + 1e-12))
        return float(wave.size / sample_rate) if rms < threshold else 0.0
    frames = _frame_signal(wave, frame, hop)
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)
    silent = frame_rms < threshold
    longest = 0
    current = 0
    for flag in silent:
        if flag:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return float(longest * hop / sample_rate)


def _prosody(wave: np.ndarray, sample_rate: int, config: FeatureConfig) -> ProsodyEvidence:
    """Relative dynamics only. Absolute RMS/peak are excluded as emotion drivers."""
    frame = max(256, config.frame_length // 2)
    hop = max(128, config.hop_length // 2)
    if wave.size < frame:
        return ProsodyEvidence()

    frames = _frame_signal(wave, frame, hop)
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1) + config.eps)
    # Scale-invariant activity gate: uniform gain must not rewrite relative prosody.
    # Absolute silence_rms_threshold alone makes quiet-but-valid speech look sparse
    # and inflates energy CV → false non-neutral tone.
    peak_rms = float(np.max(frame_rms) + config.eps)
    rel_thresh = max(peak_rms * 0.08, config.eps * 10.0)
    active = frame_rms >= rel_thresh
    active_ratio = float(np.mean(active)) if active.size else 0.0
    active_rms = frame_rms[active] if np.any(active) else frame_rms

    mean_rms = float(np.mean(active_rms) + config.eps)
    energy_cv = float(np.std(active_rms) / mean_rms)
    energy_range_db = float(
        20.0 * np.log10((np.max(active_rms) + config.eps) / (np.min(active_rms) + config.eps))
    )

    zcr_frames = np.array([_frame_zcr(frame_row) for frame_row in frames], dtype=np.float64)
    active_zcr = zcr_frames[active] if np.any(active) else zcr_frames
    zcr_mean = float(np.mean(active_zcr) + config.eps)
    zcr_cv = float(np.std(active_zcr) / zcr_mean)

    pitch_hz, pitch_cv = _pitch_proxy(wave, sample_rate, config, activity_threshold=rel_thresh)
    # Burst rate among active frames as a crude speaking-rate proxy.
    if active.size >= 2:
        transitions = np.count_nonzero(active[1:] & ~active[:-1])
        speaking_rate = float(transitions / max(wave.size / sample_rate, config.eps))
    else:
        speaking_rate = 0.0

    return ProsodyEvidence(
        energy_cv=energy_cv,
        energy_range_db=energy_range_db,
        zcr_cv=zcr_cv,
        pitch_proxy_hz=pitch_hz,
        pitch_proxy_cv=pitch_cv,
        speaking_rate_proxy=speaking_rate,
        active_ratio=active_ratio,
    )


def _frame_zcr(frame: np.ndarray) -> float:
    if frame.size < 2:
        return 0.0
    signs = np.sign(frame)
    signs[signs == 0] = 1.0
    return float(np.count_nonzero(signs[1:] * signs[:-1] < 0) / (frame.size - 1))


def _pitch_proxy(
    wave: np.ndarray,
    sample_rate: int,
    config: FeatureConfig,
    *,
    activity_threshold: float | None = None,
) -> tuple[float, float]:
    """Autocorrelation pitch proxy on active frames. Returns (mean_hz, cv)."""
    frame = max(512, config.frame_length)
    hop = max(256, config.hop_length)
    if wave.size < frame:
        return 0.0, 0.0

    min_hz, max_hz = 80.0, 400.0
    min_lag = int(sample_rate / max_hz)
    max_lag = int(sample_rate / min_hz)
    pitches: list[float] = []

    frames = _frame_signal(wave, frame, hop)
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1) + config.eps)
    peak_rms = float(np.max(frame_rms) + config.eps)
    thresh = (
        float(activity_threshold)
        if activity_threshold is not None
        else max(peak_rms * 0.08, config.eps * 10.0)
    )
    for row, rms in zip(frames, frame_rms, strict=False):
        if rms < thresh:
            continue
        windowed = row * signal.windows.hann(frame, sym=False)
        corr = signal.correlate(windowed, windowed, mode="full")
        corr = corr[corr.size // 2 :]
        if max_lag >= corr.size:
            continue
        segment = corr[min_lag : max_lag + 1]
        if segment.size == 0 or corr[0] <= 0:
            continue
        lag = int(np.argmax(segment)) + min_lag
        if corr[lag] / (corr[0] + config.eps) < 0.3:
            continue
        pitches.append(float(sample_rate / lag))

    if not pitches:
        return 0.0, 0.0
    arr = np.asarray(pitches, dtype=np.float64)
    mean = float(np.mean(arr))
    cv = float(np.std(arr) / (mean + config.eps))
    return mean, cv


def _overlap_score(
    wave: np.ndarray,
    sample_rate: int,
    config: FeatureConfig,
    prosody: ProsodyEvidence,
) -> float:
    """
    Conservative double-talk proxy: high residual energy after a crude harmonic
    notch plus elevated ZCR variability in active speech. Not a diarizer.
    """
    frame = max(512, config.frame_length)
    hop = max(256, config.hop_length)
    if wave.size < frame or prosody.active_ratio < 0.1:
        return 0.0

    frames = _frame_signal(wave, frame, hop)
    residuals: list[float] = []
    for row in frames:
        rms = float(np.sqrt(np.mean(np.square(row)) + config.eps))
        if rms < config.silence_rms_threshold:
            continue
        # Highpass residual as a stand-in for competing speech / non-harmonic energy.
        b, a = signal.butter(2, 0.35, btype="highpass")
        residual = signal.lfilter(b, a, row)
        resid_rms = float(np.sqrt(np.mean(np.square(residual)) + config.eps))
        residuals.append(resid_rms / (rms + config.eps))

    if not residuals:
        return 0.0
    residual_score = float(np.clip(np.mean(residuals), 0.0, 1.0))
    zcr_term = float(np.clip(prosody.zcr_cv / 1.2, 0.0, 1.0))
    return float(np.clip(0.65 * residual_score + 0.35 * zcr_term, 0.0, 1.0))


# Type check helper for Protocol satisfaction
def _as_extractor(extractor: BaselineFeatureExtractor) -> FeatureExtractor:
    return extractor
