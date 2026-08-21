"""Energy-based VAD to separate speech-dominant vs candidate background regions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.features.acoustic import _frame_signal
from app.inference.non_emotion.thresholds import NonEmotionThresholds


@dataclass
class VadResult:
    frame_hop_seconds: float
    speech_mask: np.ndarray  # bool per frame
    speech_ratio: float
    nonspeech_ratio: float
    speech_rms: float
    nonspeech_rms: float
    noise_floor_rms: float
    snr_db: float
    longest_nonspeech_seconds: float
    nonspeech_flatness: float
    speech_samples: np.ndarray
    nonspeech_samples: np.ndarray


def run_vad(
    wave: np.ndarray,
    sample_rate: int,
    *,
    thresholds: NonEmotionThresholds | None = None,
) -> VadResult:
    thr = thresholds or NonEmotionThresholds()
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    if wave.size == 0:
        empty = np.zeros(0, dtype=np.float32)
        return VadResult(
            frame_hop_seconds=0.0,
            speech_mask=np.zeros(0, dtype=bool),
            speech_ratio=0.0,
            nonspeech_ratio=1.0,
            speech_rms=0.0,
            nonspeech_rms=0.0,
            noise_floor_rms=0.0,
            snr_db=0.0,
            longest_nonspeech_seconds=0.0,
            nonspeech_flatness=0.0,
            speech_samples=empty,
            nonspeech_samples=empty,
        )

    frame = max(int(thr.vad_frame_ms * sample_rate / 1000.0), 64)
    hop = max(int(thr.vad_hop_ms * sample_rate / 1000.0), 32)
    frames = _frame_signal(wave, frame, hop)
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)
    noise_floor = float(np.percentile(frame_rms, 20.0))
    speech_cut = noise_floor * (10.0 ** (thr.vad_energy_db_offset / 20.0))
    speech_mask = frame_rms >= max(speech_cut, 1e-4)

    # Enforce minimum run lengths (simple morphological smoothing)
    min_speech = max(1, int(thr.vad_min_speech_ms / thr.vad_hop_ms))
    min_nonspeech = max(1, int(thr.vad_min_nonspeech_ms / thr.vad_hop_ms))
    speech_mask = _smooth_runs(speech_mask, min_true=min_speech, min_false=min_nonspeech)

    hop_s = hop / float(sample_rate)
    speech_ratio = float(np.mean(speech_mask)) if speech_mask.size else 0.0
    nonspeech_ratio = 1.0 - speech_ratio

    speech_rms = float(np.mean(frame_rms[speech_mask])) if np.any(speech_mask) else 0.0
    nonspeech_rms = float(np.mean(frame_rms[~speech_mask])) if np.any(~speech_mask) else noise_floor
    snr = float(20.0 * np.log10((speech_rms + 1e-12) / (noise_floor + 1e-12)))

    longest = _longest_false_run_seconds(speech_mask, hop_s)

    # Reconstruct approximate sample masks for spectral stats on regions
    sample_speech = np.zeros(wave.size, dtype=bool)
    for i, is_speech in enumerate(speech_mask):
        start = i * hop
        end = min(wave.size, start + frame)
        if is_speech:
            sample_speech[start:end] = True
    speech_samples = wave[sample_speech]
    nonspeech_samples = wave[~sample_speech]
    nonspeech_flatness = _spectral_flatness(nonspeech_samples, sample_rate) if nonspeech_samples.size > frame else 0.0

    return VadResult(
        frame_hop_seconds=hop_s,
        speech_mask=speech_mask,
        speech_ratio=speech_ratio,
        nonspeech_ratio=nonspeech_ratio,
        speech_rms=speech_rms,
        nonspeech_rms=nonspeech_rms,
        noise_floor_rms=noise_floor,
        snr_db=snr,
        longest_nonspeech_seconds=longest,
        nonspeech_flatness=nonspeech_flatness,
        speech_samples=speech_samples.astype(np.float32, copy=False),
        nonspeech_samples=nonspeech_samples.astype(np.float32, copy=False),
    )


def _smooth_runs(mask: np.ndarray, *, min_true: int, min_false: int) -> np.ndarray:
    out = mask.copy()
    n = out.size
    i = 0
    while i < n:
        j = i
        while j < n and out[j] == out[i]:
            j += 1
        run = j - i
        if out[i] and run < min_true:
            out[i:j] = False
        elif (not out[i]) and run < min_false and i > 0 and j < n:
            out[i:j] = True
        i = j
    return out


def _longest_false_run_seconds(speech_mask: np.ndarray, hop_s: float) -> float:
    longest = 0
    current = 0
    for flag in speech_mask:
        if not flag:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return float(longest * hop_s)


def _spectral_flatness(samples: np.ndarray, sample_rate: int) -> float:
    if samples.size < 256:
        return 0.0
    window = np.hanning(min(1024, samples.size))
    chunk = samples[: window.size] * window
    power = np.abs(np.fft.rfft(chunk)) ** 2 + 1e-12
    geo = float(np.exp(np.mean(np.log(power))))
    arith = float(np.mean(power))
    return float(geo / arith)
