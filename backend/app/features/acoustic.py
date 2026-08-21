"""Deterministic acoustic feature helpers.

Uses NumPy / SciPy for spectral estimates rather than hand-rolled FFTs.
These features support quality/noise/silence analysis; they are not emotion labels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import signal

from app.audio.models import AudioClip, AudioSegment


@dataclass(frozen=True)
class AcousticFeatures:
    rms_energy: float
    peak: float
    crest_factor: float
    zero_crossing_rate: float
    spectral_centroid: float
    spectral_bandwidth: float
    spectral_rolloff: float
    spectral_flatness: float
    estimated_snr_db: float
    silence_ratio: float
    sample_rate: int
    duration_seconds: float
    num_samples: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class FeatureConfig:
    frame_length: int = 1024
    hop_length: int = 512
    rolloff_percentile: float = 0.85
    silence_rms_threshold: float = 0.01
    snr_noise_percentile: float = 20.0
    eps: float = 1e-12


def extract_acoustic_features(
    samples: np.ndarray,
    sample_rate: int,
    *,
    config: FeatureConfig | None = None,
) -> AcousticFeatures:
    config = config or FeatureConfig()
    wave = np.asarray(samples, dtype=np.float32).reshape(-1)
    n = int(wave.shape[0])
    duration = float(n / sample_rate) if sample_rate > 0 else 0.0

    if n == 0:
        return AcousticFeatures(
            rms_energy=0.0,
            peak=0.0,
            crest_factor=0.0,
            zero_crossing_rate=0.0,
            spectral_centroid=0.0,
            spectral_bandwidth=0.0,
            spectral_rolloff=0.0,
            spectral_flatness=0.0,
            estimated_snr_db=0.0,
            silence_ratio=1.0,
            sample_rate=sample_rate,
            duration_seconds=0.0,
            num_samples=0,
        )

    rms = float(np.sqrt(np.mean(np.square(wave)) + config.eps))
    peak = float(np.max(np.abs(wave)))
    crest = float(peak / (rms + config.eps))
    zcr = _zero_crossing_rate(wave)
    centroid, bandwidth, rolloff, flatness = _spectral_stats(wave, sample_rate, config)
    snr = _estimate_snr_db(wave, config)
    silence = _silence_ratio(wave, sample_rate, config)

    return AcousticFeatures(
        rms_energy=rms,
        peak=peak,
        crest_factor=crest,
        zero_crossing_rate=zcr,
        spectral_centroid=centroid,
        spectral_bandwidth=bandwidth,
        spectral_rolloff=rolloff,
        spectral_flatness=flatness,
        estimated_snr_db=snr,
        silence_ratio=silence,
        sample_rate=sample_rate,
        duration_seconds=duration,
        num_samples=n,
    )


def features_from_clip(clip: AudioClip, *, config: FeatureConfig | None = None) -> AcousticFeatures:
    return extract_acoustic_features(clip.as_float32(), clip.sample_rate, config=config)


def features_from_segment(
    segment: AudioSegment,
    *,
    config: FeatureConfig | None = None,
) -> AcousticFeatures:
    return extract_acoustic_features(segment.as_float32(), segment.sample_rate, config=config)


def _zero_crossing_rate(wave: np.ndarray) -> float:
    if wave.size < 2:
        return 0.0
    signs = np.sign(wave)
    signs[signs == 0] = 1.0
    crossings = np.count_nonzero(signs[1:] * signs[:-1] < 0)
    return float(crossings / (wave.size - 1))


def _frame_signal(wave: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    if wave.size < frame_length:
        padded = np.pad(wave, (0, frame_length - wave.size))
        return padded.reshape(1, frame_length)
    num_frames = 1 + (wave.size - frame_length) // hop_length
    frames = np.lib.stride_tricks.as_strided(
        wave,
        shape=(num_frames, frame_length),
        strides=(wave.strides[0] * hop_length, wave.strides[0]),
        writeable=False,
    )
    return np.asarray(frames)


def _spectral_stats(
    wave: np.ndarray,
    sample_rate: int,
    config: FeatureConfig,
) -> tuple[float, float, float, float]:
    frames = _frame_signal(wave, config.frame_length, config.hop_length)
    window = signal.windows.hann(config.frame_length, sym=False).astype(np.float32)
    windowed = frames * window
    spectrum = np.fft.rfft(windowed, axis=1)
    magnitude = np.abs(spectrum) + config.eps
    power = np.square(magnitude)
    freqs = np.fft.rfftfreq(config.frame_length, d=1.0 / sample_rate)

    power_sum = np.sum(power, axis=1, keepdims=True) + config.eps
    centroid_frames = np.sum(freqs * power, axis=1) / power_sum[:, 0]
    centroid = float(np.mean(centroid_frames))

    bandwidth_frames = np.sqrt(
        np.sum(np.square(freqs - centroid_frames[:, None]) * power, axis=1) / power_sum[:, 0]
    )
    bandwidth = float(np.mean(bandwidth_frames))

    cumulative = np.cumsum(power, axis=1)
    thresholds = config.rolloff_percentile * cumulative[:, -1]
    rolloff_idxs = np.array(
        [int(np.searchsorted(cumulative[i], thresholds[i])) for i in range(cumulative.shape[0])]
    )
    rolloff_idxs = np.clip(rolloff_idxs, 0, len(freqs) - 1)
    rolloff = float(np.mean(freqs[rolloff_idxs]))

    # Spectral flatness: geometric mean / arithmetic mean of power spectrum.
    log_power = np.log(power)
    geo = np.exp(np.mean(log_power, axis=1))
    arith = np.mean(power, axis=1) + config.eps
    flatness = float(np.mean(geo / arith))

    return centroid, bandwidth, rolloff, flatness


def _estimate_snr_db(wave: np.ndarray, config: FeatureConfig) -> float:
    """Estimate SNR from frame energies: signal ≈ high percentile, noise ≈ low percentile."""
    frame = max(256, config.frame_length // 2)
    hop = max(128, config.hop_length // 2)
    if wave.size < frame:
        return 0.0
    frames = _frame_signal(wave, frame, hop)
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1) + config.eps)
    noise = float(np.percentile(frame_rms, config.snr_noise_percentile))
    signal_level = float(np.percentile(frame_rms, 90.0))
    if signal_level <= noise:
        # Continuous tones with flat energy → little separable noise floor.
        signal_level = float(np.max(frame_rms))
    return float(20.0 * np.log10((signal_level + config.eps) / (noise + config.eps)))


def _silence_ratio(wave: np.ndarray, sample_rate: int, config: FeatureConfig) -> float:
    frame = max(int(0.02 * sample_rate), 64)
    hop = max(frame // 2, 32)
    if wave.size < frame:
        rms = float(np.sqrt(np.mean(np.square(wave)) + config.eps))
        return 1.0 if rms < config.silence_rms_threshold else 0.0
    frames = _frame_signal(wave, frame, hop)
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1) + config.eps)
    silent = frame_rms < config.silence_rms_threshold
    return float(np.mean(silent))
