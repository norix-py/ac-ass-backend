"""Technical audio-quality analysis — independent of environmental noise and emotion."""

from __future__ import annotations

import numpy as np
from scipy import signal

from app.domain.internals import QualityPartial
from app.domain.schema import AudioQuality
from app.features.acoustic import FeatureConfig, _frame_signal
from app.inference.non_emotion.thresholds import NonEmotionThresholds
from app.inference.non_emotion.vad import VadResult


def analyze_quality(
    wave: np.ndarray,
    sample_rate: int,
    vad: VadResult,
    *,
    thresholds: NonEmotionThresholds | None = None,
    feature_config: FeatureConfig | None = None,
) -> tuple[QualityPartial, dict[str, float | str | bool | int]]:
    """
    Mark impairment only with meaningful technical evidence.

    Ordinary telephone bandwidth / codec coloration alone is NOT impairment.
    """
    thr = thresholds or NonEmotionThresholds()
    cfg = feature_config or FeatureConfig()
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)

    clipping = _clipping_ratio(wave)
    discontinuity = _discontinuity_rate(wave, sample_rate, cfg)
    bandwidth_ratio = _bandwidth_ratio(wave, sample_rate, cfg)
    flatness_speech = _spectral_flatness(
        vad.speech_samples if vad.speech_samples.size else wave, sample_rate
    )
    echo_ratio = _echo_indicator(wave, sample_rate)
    dead_ratio = float(vad.nonspeech_ratio) if vad.speech_ratio < 0.12 else 0.0
    rms = float(np.sqrt(np.mean(np.square(wave)) + 1e-12)) if wave.size else 0.0
    peak = float(np.max(np.abs(wave))) if wave.size else 0.0
    crest_full = float(peak / (rms + 1e-12))
    crest_speech = _speech_crest(wave, sample_rate, vad, cfg)

    evidence: dict[str, float | str | bool | int] = {
        "clipping_ratio": clipping,
        "discontinuity_rate": discontinuity,
        "bandwidth_ratio": bandwidth_ratio,
        "speech_flatness": flatness_speech,
        "echo_ratio": echo_ratio,
        "dead_region_ratio": dead_ratio,
        "rms_energy": rms,
        "crest_factor": crest_full,
        "crest_factor_speech": crest_speech,
        "quality_from_noise_present": False,
        "quality_from_emotion": False,
        "telephony_bandwidth_ok": bandwidth_ratio >= thr.quality_bandwidth_ratio_muffled,
    }

    reasons: list[str] = []
    severe = 0
    slight = 0

    if clipping >= thr.quality_clipping_severe:
        severe += 2
        reasons.append("clipping")
    elif clipping >= thr.quality_clipping_slight:
        slight += 1
        reasons.append("mild_clipping")

    if discontinuity >= thr.quality_discontinuity_severe:
        severe += 2
        reasons.append("packet_loss_like_discontinuities")
    elif discontinuity >= thr.quality_discontinuity_slight:
        slight += 1
        reasons.append("discontinuities")

    # Muffling beyond normal telephony — not ordinary narrowband call audio
    if (
        bandwidth_ratio <= thr.quality_bandwidth_ratio_muffled
        and rms > thr.quality_low_rms
        and flatness_speech >= 0.08
        and vad.speech_ratio > 0.1
    ):
        slight += 1
        reasons.append("muffling_beyond_telephony")

    if rms > 0 and rms < thr.quality_low_rms and vad.speech_ratio > 0.05:
        slight += 1
        reasons.append("severe_low_level")

    # Static / hiss on speech — technical artifact (high flatness), not env noise label
    if flatness_speech >= thr.quality_static_flatness and vad.speech_ratio > 0.15:
        slight += 1
        reasons.append("static_hiss")

    if echo_ratio >= thr.quality_echo_ratio:
        slight += 1
        reasons.append("substantial_echo")

    if dead_ratio >= thr.quality_dead_region_ratio and wave.size / sample_rate >= 1.0:
        slight += 1
        reasons.append("dropout_dead_regions")

    # Distortion: speech-gated crest. Alone only if extreme; else needs support cue.
    if crest_speech >= thr.quality_distortion_crest:
        slight += 1
        reasons.append("strong_distortion")
    elif crest_speech >= thr.quality_distortion_crest_with_support and (
        clipping >= thr.quality_clipping_slight * 0.5 or discontinuity >= thr.quality_discontinuity_slight
    ):
        slight += 1
        reasons.append("distortion_with_support")

    evidence["slight_cue_count"] = slight
    evidence["severe_cue_count"] = severe

    if severe >= 1:
        quality = AudioQuality.SEVERELY_IMPAIRED
        confidence = 0.82
        score = 0.2
    elif slight >= thr.quality_min_slight_cues:
        quality = AudioQuality.SLIGHTLY_IMPAIRED
        confidence = 0.74
        score = 0.5
    elif slight >= 1 and severe == 0:
        # Single slight cue is advisory only — still clear for contract output
        quality = AudioQuality.CLEAR
        confidence = 0.7
        score = 0.78
        evidence["advisory_reasons"] = ",".join(reasons)
        reasons = []
    else:
        quality = AudioQuality.CLEAR
        confidence = 0.8
        score = 0.9

    evidence["audio_quality"] = quality.value
    evidence["quality_score"] = score
    evidence["quality_reasons"] = ",".join(reasons)

    return QualityPartial(quality=quality, reasons=reasons, confidence=confidence), evidence


def _speech_crest(
    wave: np.ndarray,
    sample_rate: int,
    vad: VadResult,
    config: FeatureConfig,
) -> float:
    """Crest factor on active speech frames only — avoids quiet-floor inflation."""
    frame = max(256, config.frame_length // 2)
    hop = max(128, config.hop_length // 2)
    if wave.size < frame:
        peak = float(np.max(np.abs(wave))) if wave.size else 0.0
        rms = float(np.sqrt(np.mean(np.square(wave)) + 1e-12)) if wave.size else 0.0
        return float(peak / (rms + 1e-12))
    frames = _frame_signal(wave, frame, hop)
    rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)
    cut = max(float(vad.noise_floor_rms) * 2.0, config.silence_rms_threshold)
    active = rms >= cut
    if not np.any(active):
        return 0.0
    peaks = np.max(np.abs(frames[active]), axis=1)
    active_rms = rms[active]
    crests = peaks / (active_rms + 1e-12)
    return float(np.median(crests))


def _clipping_ratio(wave: np.ndarray, threshold: float = 0.99) -> float:
    if wave.size == 0:
        return 0.0
    return float(np.mean(np.abs(wave) >= threshold))


def _discontinuity_rate(wave: np.ndarray, sample_rate: int, config: FeatureConfig) -> float:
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


def _bandwidth_ratio(wave: np.ndarray, sample_rate: int, config: FeatureConfig) -> float:
    if wave.size < config.frame_length:
        return 1.0
    from app.features.acoustic import extract_acoustic_features

    feats = extract_acoustic_features(wave, sample_rate, config=config)
    return float(feats.spectral_rolloff / max(sample_rate / 2.0, 1.0))


def _spectral_flatness(samples: np.ndarray, sample_rate: int) -> float:
    if samples.size < 256:
        return 0.0
    n = min(1024, samples.size)
    window = np.hanning(n)
    power = np.abs(np.fft.rfft(samples[:n] * window)) ** 2 + 1e-12
    return float(np.exp(np.mean(np.log(power))) / np.mean(power))


def _echo_indicator(wave: np.ndarray, sample_rate: int) -> float:
    if wave.size < sample_rate // 2:
        return 0.0
    step = max(1, sample_rate // 4000)
    x = wave[::step]
    x = x - float(np.mean(x))
    if x.size < 64:
        return 0.0
    corr = signal.correlate(x, x, mode="full")
    corr = corr[corr.size // 2 :]
    if corr[0] <= 0:
        return 0.0
    min_lag = int(0.03 * (sample_rate / step))
    max_lag = int(0.25 * (sample_rate / step))
    max_lag = min(max_lag, corr.size - 1)
    if max_lag <= min_lag:
        return 0.0
    secondary = float(np.max(corr[min_lag : max_lag + 1]))
    return float(np.clip(secondary / (corr[0] + 1e-12), 0.0, 1.0))
