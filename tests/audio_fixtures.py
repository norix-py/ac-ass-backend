"""Synthetic audio fixtures for deterministic preprocessing tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), samples.astype(np.float32), sample_rate, subtype="FLOAT")
    return path


def silence(duration_s: float = 1.0, sample_rate: int = 16000) -> np.ndarray:
    return np.zeros(int(duration_s * sample_rate), dtype=np.float32)


def sine_wave(
    duration_s: float = 1.0,
    sample_rate: int = 16000,
    freq_hz: float = 440.0,
    amplitude: float = 0.5,
) -> np.ndarray:
    t = np.arange(int(duration_s * sample_rate), dtype=np.float32) / sample_rate
    return (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def white_noise(
    duration_s: float = 1.0,
    sample_rate: int = 16000,
    amplitude: float = 0.3,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (amplitude * rng.standard_normal(int(duration_s * sample_rate))).astype(np.float32)


def speech_like_bursts(
    duration_s: float = 2.0,
    sample_rate: int = 16000,
    burst_hz: float = 180.0,
) -> np.ndarray:
    """Alternating energy bursts and near-silence — speech-like duty cycle."""
    n = int(duration_s * sample_rate)
    out = np.zeros(n, dtype=np.float32)
    burst_len = int(0.12 * sample_rate)
    gap = int(0.18 * sample_rate)
    t = 0
    while t < n:
        end = min(n, t + burst_len)
        idx = np.arange(end - t, dtype=np.float32) / sample_rate
        envelope = np.hanning(end - t).astype(np.float32)
        out[t:end] = (0.45 * envelope * np.sin(2.0 * np.pi * burst_hz * idx)).astype(np.float32)
        t = end + gap
    return out


def clipped_waveform(
    duration_s: float = 1.0,
    sample_rate: int = 16000,
    freq_hz: float = 220.0,
) -> np.ndarray:
    wave = sine_wave(duration_s, sample_rate, freq_hz, amplitude=1.8)
    return np.clip(wave, -1.0, 1.0).astype(np.float32)


def low_volume_signal(
    duration_s: float = 1.0,
    sample_rate: int = 16000,
    freq_hz: float = 300.0,
) -> np.ndarray:
    return sine_wave(duration_s, sample_rate, freq_hz, amplitude=0.005)


def bandlimited_telephony_speech(
    duration_s: float = 2.5,
    sample_rate: int = 16000,
    seed: int = 1,
) -> np.ndarray:
    """Clean-ish speech-like content filtered to ~300–3400 Hz (ordinary telephony)."""
    from scipy import signal as sp

    base = speech_like_bursts(duration_s, sample_rate, burst_hz=160.0)
    # Mild additive room tone far below speech
    base = base + 0.005 * white_noise(duration_s, sample_rate, amplitude=1.0, seed=seed)
    nyq = sample_rate / 2.0
    sos = sp.butter(4, [300.0 / nyq, 3400.0 / nyq], btype="band", output="sos")
    filtered = sp.sosfilt(sos, base).astype(np.float32)
    peak = float(np.max(np.abs(filtered)) + 1e-12)
    return (0.55 * filtered / peak).astype(np.float32)


def television_behind_speech(
    duration_s: float = 3.0,
    sample_rate: int = 16000,
    seed: int = 2,
) -> np.ndarray:
    """Speech with persistent midband modulated bed (TV-like under-speech noise)."""
    from scipy import signal as sp

    speech = speech_like_bursts(duration_s, sample_rate, burst_hz=170.0)
    n = speech.shape[0]
    rng = np.random.default_rng(seed)
    # Broadband bed with slow amplitude modulation
    bed = rng.standard_normal(n).astype(np.float32)
    nyq = sample_rate / 2.0
    sos = sp.butter(2, [400.0 / nyq, 4500.0 / nyq], btype="band", output="sos")
    bed = sp.sosfilt(sos, bed).astype(np.float32)
    t = np.arange(n, dtype=np.float32) / sample_rate
    mod = (0.55 + 0.45 * np.sin(2.0 * np.pi * 2.5 * t)).astype(np.float32)
    bed = 0.12 * bed * mod
    peak = float(np.max(np.abs(speech)) + 1e-12)
    speech = (0.55 * speech / peak).astype(np.float32)
    return (speech + bed).astype(np.float32)


def sharp_static_interference(
    duration_s: float = 3.0,
    sample_rate: int = 16000,
    seed: int = 3,
) -> np.ndarray:
    """Speech with impulsive high-frequency static bursts."""
    from scipy import signal as sp

    speech = speech_like_bursts(duration_s, sample_rate, burst_hz=155.0)
    n = speech.shape[0]
    rng = np.random.default_rng(seed)
    static = np.zeros(n, dtype=np.float32)
    burst = max(48, int(0.006 * sample_rate))
    for start in range(0, n - burst, int(0.045 * sample_rate)):
        click = rng.standard_normal(burst).astype(np.float32)
        click = np.diff(click, prepend=click[:1])
        # Band-limit to upper telephony / HF hiss
        sos = sp.butter(2, [2500.0 / (sample_rate / 2.0), 0.95], btype="band", output="sos")
        click = sp.sosfilt(sos, click).astype(np.float32)
        static[start : start + burst] += 0.85 * click
    peak = float(np.max(np.abs(speech)) + 1e-12)
    speech = (0.45 * speech / peak).astype(np.float32)
    return np.clip(speech + static, -1.0, 1.0).astype(np.float32)


def road_noise_bed(
    duration_s: float = 2.5,
    sample_rate: int = 16000,
    seed: int = 5,
) -> np.ndarray:
    """Speech over continuous road-like rumble (low/mid broadband)."""
    from scipy import signal as sp

    speech = speech_like_bursts(duration_s, sample_rate, burst_hz=165.0)
    road = white_noise(duration_s, sample_rate, amplitude=1.0, seed=seed)
    nyq = sample_rate / 2.0
    sos = sp.butter(2, [120.0 / nyq, 1600.0 / nyq], btype="band", output="sos")
    rumble = sp.sosfilt(sos, road).astype(np.float32)
    # Keep some broadband energy so the bed is not mistaken for a pure tone
    road = (0.18 * rumble + 0.14 * white_noise(duration_s, sample_rate, amplitude=1.0, seed=seed + 1)).astype(
        np.float32
    )
    return (0.5 * speech / (np.max(np.abs(speech)) + 1e-12) + road).astype(np.float32)


def office_chatter_bed(
    duration_s: float = 2.5,
    sample_rate: int = 16000,
    seed: int = 4,
) -> np.ndarray:
    """Foreground speech plus distant multi-talker-like midband chatter."""
    from scipy import signal as sp

    speech = speech_like_bursts(duration_s, sample_rate, burst_hz=180.0)
    n = speech.shape[0]
    rng = np.random.default_rng(seed)
    # Uncorrelated chatter bed (not just delayed copy of similar bursts)
    chatter = rng.standard_normal(n).astype(np.float32)
    nyq = sample_rate / 2.0
    sos = sp.butter(2, [500.0 / nyq, 3800.0 / nyq], btype="band", output="sos")
    chatter = sp.sosfilt(sos, chatter).astype(np.float32)
    t = np.arange(n, dtype=np.float32) / sample_rate
    mod = (0.6 + 0.4 * np.sin(2.0 * np.pi * 3.0 * t)).astype(np.float32)
    bg = 0.28 * chatter * mod
    return (0.45 * speech / (np.max(np.abs(speech)) + 1e-12) + bg).astype(np.float32)


def conversational_pauses(
    duration_s: float = 6.0,
    sample_rate: int = 16000,
    pause_s: float = 1.4,
) -> np.ndarray:
    """Several ordinary turn-taking pauses (should NOT be long silence)."""
    parts: list[np.ndarray] = [speech_like_bursts(1.0, sample_rate)]
    remaining = duration_s - 1.0
    while remaining > 1.2:
        parts.append(silence(min(pause_s, remaining - 1.0), sample_rate))
        parts.append(speech_like_bursts(1.0, sample_rate))
        remaining -= pause_s + 1.0
    return np.concatenate(parts).astype(np.float32)


def genuine_dead_air(
    duration_s: float = 10.0,
    sample_rate: int = 16000,
    dead_s: float = 5.0,
) -> np.ndarray:
    """Speech, then contiguous mid-call dead air, then speech."""
    head = speech_like_bursts(2.0, sample_rate)
    mid = silence(dead_s, sample_rate)
    tail = speech_like_bursts(2.0, sample_rate)
    # Pad/trim toward requested duration
    wave = np.concatenate([head, mid, tail])
    target = int(duration_s * sample_rate)
    if wave.size < target:
        wave = np.concatenate([wave, silence((target - wave.size) / sample_rate, sample_rate)])
    return wave[:target].astype(np.float32)


def speaker_overlap_mix(
    duration_s: float = 3.0,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Two overlapping speech-like sources (simultaneous talk proxy)."""
    from scipy import signal as sp

    n = int(duration_s * sample_rate)
    a = speech_like_bursts(duration_s, sample_rate, burst_hz=140.0)
    # Second talker: noise-excited midband (less harmonic correlation with a)
    rng = np.random.default_rng(9)
    b = rng.standard_normal(n).astype(np.float32)
    nyq = sample_rate / 2.0
    sos = sp.butter(3, [300.0 / nyq, 3400.0 / nyq], btype="band", output="sos")
    b = sp.sosfilt(sos, b).astype(np.float32)
    # Syllable-like gate on b overlapping a in the middle
    gate = np.zeros(n, dtype=np.float32)
    burst = int(0.15 * sample_rate)
    gap = int(0.08 * sample_rate)
    t = int(0.2 * sample_rate)
    while t < n - burst:
        gate[t : t + burst] = 1.0
        t += burst + gap
    b = 0.55 * b * gate
    a = 0.5 * a / (np.max(np.abs(a)) + 1e-12)
    return (a + b).astype(np.float32)


def independent_stereo_overlap(
    duration_s: float = 2.5,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Stereo with both channels active at once (true dual-participant overlap)."""
    n = int(duration_s * sample_rate)
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)
    left[:] = speech_like_bursts(duration_s, sample_rate, burst_hz=150.0)
    right[:] = speech_like_bursts(duration_s, sample_rate, burst_hz=240.0)
    # Keep both active in the center half
    right[: n // 4] *= 0.05
    left[-(n // 4) :] *= 0.05
    return np.stack([left, right], axis=1).astype(np.float32)


def make_fixture_set(directory: Path, sample_rate: int = 16000) -> dict[str, Path]:
    mapping = {
        "silence.wav": silence(1.0, sample_rate),
        "sine.wav": sine_wave(1.0, sample_rate),
        "white_noise.wav": white_noise(1.0, sample_rate),
        "speech_like.wav": speech_like_bursts(2.0, sample_rate),
        "clipped.wav": clipped_waveform(1.0, sample_rate),
        "low_volume.wav": low_volume_signal(1.0, sample_rate),
        "clean_telephony.wav": bandlimited_telephony_speech(2.5, sample_rate),
        "tv_behind_speech.wav": television_behind_speech(3.0, sample_rate),
        "sharp_static.wav": sharp_static_interference(3.0, sample_rate),
        "office_chatter.wav": office_chatter_bed(2.5, sample_rate),
        "road_noise.wav": road_noise_bed(2.5, sample_rate),
        "conversational_pauses.wav": conversational_pauses(6.0, sample_rate),
        "genuine_dead_air.wav": genuine_dead_air(10.0, sample_rate, dead_s=5.0),
        "speaker_overlap.wav": speaker_overlap_mix(3.0, sample_rate),
    }
    paths: dict[str, Path] = {}
    for name, samples in mapping.items():
        paths[name] = write_wav(directory / name, samples, sample_rate)
    paths["independent_stereo_overlap.wav"] = write_wav(
        directory / "independent_stereo_overlap.wav",
        independent_stereo_overlap(2.5, sample_rate),
        sample_rate,
    )
    return paths
