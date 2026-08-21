"""Hybrid background-noise analysis — independent of emotional tone and of audio_quality."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal

from app.domain.internals import NoisePartial
from app.domain.schema import BackgroundNoiseSeverity
from app.features.acoustic import _frame_signal
from app.inference.non_emotion.events import AcousticEventClassifier, HeuristicEventClassifier
from app.inference.non_emotion.thresholds import NonEmotionThresholds
from app.inference.non_emotion.vad import VadResult


def analyze_noise(
    vad: VadResult,
    *,
    thresholds: NonEmotionThresholds | None = None,
    event_classifier: AcousticEventClassifier | None = None,
    sample_rate: int = 16000,
    wave: np.ndarray | None = None,
) -> tuple[NoisePartial, dict[str, Any]]:
    """
    Detect environmental background noise from:
    - VAD nonspeech islands
    - persistent low-level floors
    - under-speech residual / HF / transient statistics
    - optional acoustic-event hints for type (never invents presence alone)
    """
    thr = thresholds or NonEmotionThresholds()
    events = event_classifier or HeuristicEventClassifier(thr)
    evidence: dict[str, Any] = {
        "vad_speech_ratio": vad.speech_ratio,
        "vad_nonspeech_ratio": vad.nonspeech_ratio,
        "vad_snr_db": vad.snr_db,
        "vad_nonspeech_rms": vad.nonspeech_rms,
        "vad_speech_rms": vad.speech_rms,
        "vad_nonspeech_flatness": float(vad.nonspeech_flatness)
        if np.isfinite(vad.nonspeech_flatness) and vad.nonspeech_flatness < 0.99
        else 0.0,
        "noise_from_emotion": False,
    }

    speech_rms = max(vad.speech_rms, 1e-8)
    rms_ratio = float(vad.nonspeech_rms / speech_rms)
    evidence["noise_rms_ratio"] = rms_ratio

    residual = _under_speech_noise_stats(wave, sample_rate, vad, thr) if wave is not None else {
        "residual_ratio": 0.0,
        "hf_ratio": 0.0,
        "persistent_floor_ratio": 0.0,
        "transient_rate": 0.0,
        "modulation_cv": 0.0,
        "available": False,
    }
    evidence.update({f"noise_{k}": v for k, v in residual.items()})

    # --- Presence: island path OR under-speech / persistent path ---
    has_nonspeech = vad.nonspeech_ratio >= thr.noise_min_nonspeech_ratio
    energy_ok = vad.nonspeech_rms >= thr.noise_min_nonspeech_rms
    elevated = rms_ratio >= thr.noise_nonspeech_rms_ratio
    low_snr = vad.snr_db < thr.noise_floor_snr_present_db
    flat_raw = float(vad.nonspeech_flatness) if np.isfinite(vad.nonspeech_flatness) else 0.0
    # Degenerate flatness≈1.0 on tiny nonspeech slices is not reliable evidence.
    flat = bool(0.05 <= flat_raw <= 0.98 and flat_raw >= thr.noise_flatness_nonspeech)
    evidence["noise_energy_ok"] = energy_ok
    evidence["noise_flat"] = flat

    island_present = False
    if vad.speech_ratio < thr.noise_min_speech_ratio:
        # Little/no speech: require broadband-ish energy (reject pure tones/sines)
        loud_bed = (
            vad.nonspeech_rms >= max(thr.noise_min_nonspeech_rms * 3.0, 0.04)
            and flat_raw >= 0.08
        )
        island_present = bool(has_nonspeech and energy_ok and (flat or loud_bed))
    else:
        island_present = bool(has_nonspeech and energy_ok and elevated and (low_snr or flat))

    under_speech_present = False
    if residual.get("available"):
        resid = float(residual["residual_ratio"])
        hf = float(residual["hf_ratio"])
        persist = float(residual["persistent_floor_ratio"])
        trans = float(residual["transient_rate"])
        mod = float(residual["modulation_cv"])
        # Reject steady tones / flat envelopes (clean sine, steady carriers).
        dynamic_enough = mod >= 0.15 or trans >= thr.noise_transient_rate_present
        under_speech_present = bool(
            dynamic_enough
            and (
                resid >= thr.noise_residual_ratio_present
                or hf >= thr.noise_residual_hf_ratio_present
                or trans >= thr.noise_transient_rate_present
                or (
                    persist >= thr.noise_persistent_floor_ratio
                    and resid >= thr.noise_residual_ratio_present * 0.85
                    and mod >= 0.35
                )
            )
        )
    evidence["noise_island_present"] = island_present
    evidence["noise_under_speech_present"] = under_speech_present
    present = bool(island_present or under_speech_present)

    if not present:
        evidence["noise_present"] = False
        evidence["noise_type_confidence"] = 0.0
        return (
            NoisePartial(
                present=False,
                noise_type="",
                severity=BackgroundNoiseSeverity.NONE,
                confidence=0.72 if vad.snr_db >= thr.noise_floor_snr_present_db else 0.55,
            ),
            evidence,
        )

    severity = _severity(vad, thr, rms_ratio, residual)
    sev_score = {
        BackgroundNoiseSeverity.HIGH: 0.9,
        BackgroundNoiseSeverity.MEDIUM: 0.75,
        BackgroundNoiseSeverity.LOW: 0.6,
    }[severity]

    # Event type: prefer nonspeech islands; when under-speech noise dominates,
    # classify a high-pass residual (not raw speech) so event models are not
    # dominated by talk. Presence/severity stay independent of this path.
    type_samples = vad.nonspeech_samples
    if wave is not None and under_speech_present:
        residual_audio = _highpass_residual_audio(
            np.asarray(wave, dtype=np.float32).reshape(-1), sample_rate
        )
        if type_samples.size < sample_rate // 2:
            type_samples = residual_audio
        elif residual_audio.size >= sample_rate // 4:
            # Temporal mix: nonspeech + capped residual excerpt
            cap = min(residual_audio.size, sample_rate * 12)
            type_samples = np.concatenate(
                [type_samples, residual_audio[:cap]]
            ).astype(np.float32, copy=False)
    elif wave is not None and type_samples.size < sample_rate // 4:
        type_samples = np.asarray(wave, dtype=np.float32).reshape(-1)
    hint = events.classify(type_samples, sample_rate)
    residual_hint = _residual_event_hint(residual, thr)
    # Prefer residual-aware tags when under-speech noise dominates islands.
    # Residual cues never clear presence; they only compete for type.
    if under_speech_present and residual_hint is not None:
        if hint is None or residual_hint.confidence >= (hint.confidence if hint else 0) - 0.05:
            hint = residual_hint
        elif hint is not None and hint.label in {"keyboard typing", "music"} and residual_hint.label in {
            "TV",
            "sharp static",
            "road noise",
            "mechanical noise",
        }:
            # Speech-leak / click heuristics often mis-tag under-speech beds.
            hint = residual_hint
    elif residual_hint is not None and (
        hint is None or hint.confidence < thr.noise_type_min_confidence
    ):
        if hint is None or residual_hint.confidence > hint.confidence:
            hint = residual_hint

    noise_type = ""
    type_conf = 0.0
    if hint is not None and hint.confidence >= thr.noise_type_min_confidence:
        noise_type = hint.label
        type_conf = float(hint.confidence)
        evidence["event_source"] = hint.source
    else:
        noise_type = thr.noise_unspecified_label
        type_conf = float(hint.confidence) if hint is not None else 0.3
        evidence["event_source"] = hint.source if hint is not None else "none"

    evidence["noise_present"] = True
    evidence["noise_type"] = noise_type
    evidence["noise_type_confidence"] = type_conf
    evidence["noise_severity"] = severity.value
    # Preserve raw event evidence (type-only; never affects presence).
    if hint is not None:
        evidence["event_raw_label"] = hint.raw_label
        evidence["event_confidence"] = float(hint.confidence)
        evidence["event_evidence"] = [
            {"label": lab, "mass": float(mass)} for lab, mass in (hint.evidence or ())
        ]
        if hint.details:
            evidence["event_details"] = hint.details
    else:
        evidence["event_raw_label"] = ""
        evidence["event_confidence"] = 0.0
        evidence["event_evidence"] = []

    return (
        NoisePartial(
            present=True,
            noise_type=noise_type,
            severity=severity,
            confidence=min(0.92, 0.55 * sev_score + 0.35 * type_conf + 0.15),
        ),
        evidence,
    )


def _severity(
    vad: VadResult,
    thr: NonEmotionThresholds,
    rms_ratio: float,
    residual: dict[str, Any],
) -> BackgroundNoiseSeverity:
    resid = float(residual.get("residual_ratio") or 0.0)
    if (
        vad.snr_db < thr.noise_severity_high_snr_db
        or rms_ratio >= thr.noise_severity_high_ratio
        or resid >= thr.noise_severity_residual_high
    ):
        return BackgroundNoiseSeverity.HIGH
    if (
        vad.snr_db < thr.noise_severity_medium_snr_db
        or rms_ratio >= thr.noise_severity_medium_ratio
        or resid >= thr.noise_severity_residual_medium
        or float(residual.get("transient_rate") or 0.0) >= thr.noise_transient_rate_present
    ):
        return BackgroundNoiseSeverity.MEDIUM
    return BackgroundNoiseSeverity.LOW


def _under_speech_noise_stats(
    wave: np.ndarray | None,
    sample_rate: int,
    vad: VadResult,
    thr: NonEmotionThresholds,
) -> dict[str, Any]:
    if wave is None:
        return {
            "residual_ratio": 0.0,
            "hf_ratio": 0.0,
            "persistent_floor_ratio": 0.0,
            "transient_rate": 0.0,
            "modulation_cv": 0.0,
            "available": False,
        }
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    if wave.size < sample_rate // 5:
        return {
            "residual_ratio": 0.0,
            "hf_ratio": 0.0,
            "persistent_floor_ratio": 0.0,
            "transient_rate": 0.0,
            "modulation_cv": 0.0,
            "available": False,
        }

    frame = max(int(0.025 * sample_rate), 256)
    hop = max(frame // 2, 128)
    frames = _frame_signal(wave, frame, hop)
    if frames.size == 0:
        return {
            "residual_ratio": 0.0,
            "hf_ratio": 0.0,
            "persistent_floor_ratio": 0.0,
            "transient_rate": 0.0,
            "modulation_cv": 0.0,
            "available": False,
        }

    rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)
    # Align VAD mask to feature frames if lengths differ
    speech_mask = vad.speech_mask
    if speech_mask.size != rms.size:
        idx = np.linspace(0, max(speech_mask.size - 1, 0), num=rms.size).astype(int)
        speech_mask = speech_mask[idx] if speech_mask.size else np.ones(rms.size, dtype=bool)

    silence_cut = max(float(vad.noise_floor_rms) * 1.5, 1e-4)
    active = rms >= silence_cut
    speech_like = active & speech_mask if np.any(speech_mask) else active
    if not np.any(speech_like):
        speech_like = active

    # High-pass residual ≈ competing / non-harmonic energy under speech
    b, a = signal.butter(2, min(0.45, 2800.0 / (sample_rate / 2.0)), btype="highpass")
    residuals: list[float] = []
    hf_ratios: list[float] = []
    transient_flags: list[bool] = []
    for i, row in enumerate(frames):
        if not speech_like[i]:
            continue
        full = float(rms[i] + 1e-12)
        residual = signal.lfilter(b, a, row)
        resid_rms = float(np.sqrt(np.mean(np.square(residual)) + 1e-12))
        residuals.append(resid_rms / full)
        # HF band energy ratio
        spec = np.abs(np.fft.rfft(row * np.hanning(row.size))) + 1e-12
        freqs = np.fft.rfftfreq(row.size, d=1.0 / sample_rate)
        total = float(np.sum(spec**2))
        hf = float(np.sum(spec[freqs >= 3000.0] ** 2)) / total if total > 0 else 0.0
        hf_ratios.append(hf)
        # Impulsive transient: crest in residual frame
        peak = float(np.max(np.abs(residual)))
        crest = peak / (resid_rms + 1e-12)
        transient_flags.append(bool(crest >= 6.0 and hf >= 0.2))

    residual_ratio = float(np.median(residuals)) if residuals else 0.0
    hf_ratio = float(np.median(hf_ratios)) if hf_ratios else 0.0
    transient_rate = float(np.mean(transient_flags)) if transient_flags else 0.0

    # Persistent low-level floor among quieter active frames (between syllables)
    quiet_active = active & (rms <= np.percentile(rms[active], 35.0)) if np.any(active) else active
    floor_rms = float(np.mean(rms[quiet_active])) if np.any(quiet_active) else float(vad.noise_floor_rms)
    speech_peak = float(np.percentile(rms[speech_like], 75.0)) if np.any(speech_like) else float(
        np.percentile(rms, 75.0) if rms.size else 1e-3
    )
    persistent_floor_ratio = float(floor_rms / (speech_peak + 1e-12))

    speech_rms_series = rms[speech_like] if np.any(speech_like) else rms
    modulation_cv = float(np.std(speech_rms_series) / (np.mean(speech_rms_series) + 1e-12))

    return {
        "residual_ratio": residual_ratio,
        "hf_ratio": hf_ratio,
        "persistent_floor_ratio": persistent_floor_ratio,
        "transient_rate": transient_rate,
        "modulation_cv": modulation_cv,
        "available": True,
    }


def _highpass_residual_audio(wave: np.ndarray, sample_rate: int) -> np.ndarray:
    """High-pass residual used only for type classification windows."""
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    if wave.size < max(256, sample_rate // 8):
        return wave
    b, a = signal.butter(2, min(0.45, 2800.0 / (sample_rate / 2.0)), btype="highpass")
    return signal.lfilter(b, a, wave).astype(np.float32)


def _residual_event_hint(
    residual: dict[str, Any],
    thr: NonEmotionThresholds,
):
    from app.inference.non_emotion.events import EventHint

    if not residual.get("available"):
        return None
    trans = float(residual.get("transient_rate") or 0.0)
    hf = float(residual.get("hf_ratio") or 0.0)
    resid = float(residual.get("residual_ratio") or 0.0)
    mod = float(residual.get("modulation_cv") or 0.0)

    # Television-like: persistent modulated bed under speech, low impulse.
    # Checked before static so midband modulated beds are not labeled as hiss
    # solely because residual energy reaches the upper band.
    # Require either a clear residual floor or very strong modulation — moderate
    # beds stay unspecified rather than forcing a wrong category.
    tv_resid_floor = max(0.10, thr.noise_residual_ratio_present - 0.02)
    if (
        resid >= tv_resid_floor
        and mod >= 0.55
        and hf < 0.22
        and trans < 0.08
        and (resid >= 0.18 or mod >= 1.2)
    ):
        return EventHint(
            "TV",
            min(0.72, 0.42 + 0.40 * resid + 0.12 * min(mod, 1.5)),
            "residual_heuristic",
            raw_label="residual_tv",
        )

    # Sharp static: impulsive or clearly HF-heavy residual under speech
    if resid >= 0.16 and (
        trans >= max(0.03, thr.noise_transient_rate_present * 0.45) or hf >= 0.16
    ):
        return EventHint(
            "sharp static",
            min(0.75, 0.48 + 0.4 * max(trans, hf) + 0.15 * resid),
            "residual_heuristic",
            raw_label="residual_static",
        )
    return None
