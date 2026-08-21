"""Controlled audio transforms for metamorphic robustness tests.

Generates synthetic variants only. Never reads expected labels from the three
trial call files.
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from scipy import signal as sp


@dataclass(frozen=True)
class Waveform:
    samples: np.ndarray  # float32 mono or (n, ch)
    sample_rate: int

    @property
    def duration_seconds(self) -> float:
        n = self.samples.shape[0]
        return float(n) / float(self.sample_rate)

    def mono(self) -> np.ndarray:
        if self.samples.ndim == 1:
            return self.samples.astype(np.float32)
        return np.mean(self.samples.astype(np.float32), axis=1)


def _ensure_float(samples: np.ndarray) -> np.ndarray:
    return np.asarray(samples, dtype=np.float32)


def speech_like_base(
    duration_s: float = 4.0,
    sample_rate: int = 16000,
    burst_hz: float = 170.0,
) -> Waveform:
    """Representative speech-like content (synthetic; not trial audio)."""
    n = int(duration_s * sample_rate)
    out = np.zeros(n, dtype=np.float32)
    burst_len = int(0.12 * sample_rate)
    gap = int(0.18 * sample_rate)
    t = 0
    while t < n:
        end = min(n, t + burst_len)
        idx = np.arange(end - t, dtype=np.float32) / sample_rate
        envelope = np.hanning(end - t).astype(np.float32)
        out[t:end] = (0.45 * envelope * np.sin(2.0 * np.pi * burst_hz * idx)).astype(
            np.float32
        )
        t = end + gap
    return Waveform(out, sample_rate)


def telephony_base(duration_s: float = 4.0, sample_rate: int = 16000, seed: int = 11) -> Waveform:
    base = speech_like_base(duration_s, sample_rate).mono()
    rng = np.random.default_rng(seed)
    base = base + 0.005 * rng.standard_normal(base.shape[0]).astype(np.float32)
    nyq = sample_rate / 2.0
    sos = sp.butter(4, [300.0 / nyq, min(3400.0 / nyq, 0.99)], btype="band", output="sos")
    filtered = sp.sosfilt(sos, base).astype(np.float32)
    peak = float(np.max(np.abs(filtered)) + 1e-12)
    return Waveform((0.55 * filtered / peak).astype(np.float32), sample_rate)


def write_audio(path: Path, wave: Waveform, *, subtype: str = "PCM_16") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), _ensure_float(wave.samples), wave.sample_rate, subtype=subtype)
    return path


def scale_volume(wave: Waveform, factor: float) -> Waveform:
    scaled = np.clip(wave.samples.astype(np.float64) * factor, -0.99, 0.99)
    return Waveform(scaled.astype(np.float32), wave.sample_rate)


def mild_clip(wave: Waveform, threshold: float = 0.72) -> Waveform:
    """Mild hard-clip without turning the whole file into square waves."""
    mono = wave.mono()
    peak = float(np.max(np.abs(mono)) + 1e-12)
    boosted = mono / peak * 1.15
    clipped = np.clip(boosted, -threshold, threshold).astype(np.float32)
    # Renormalize slightly so energy remains speech-like
    clipped = (0.85 * clipped / (np.max(np.abs(clipped)) + 1e-12)).astype(np.float32)
    return Waveform(clipped, wave.sample_rate)


def telephone_band_limit(wave: Waveform) -> Waveform:
    mono = wave.mono()
    sr = wave.sample_rate
    nyq = sr / 2.0
    low = 300.0 / nyq
    high = min(3400.0 / nyq, 0.99)
    sos = sp.butter(4, [low, high], btype="band", output="sos")
    filtered = sp.sosfilt(sos, mono).astype(np.float32)
    peak = float(np.max(np.abs(filtered)) + 1e-12)
    return Waveform((0.6 * filtered / peak).astype(np.float32), sr)


def resample(wave: Waveform, target_sr: int) -> Waveform:
    mono = wave.mono()
    if target_sr == wave.sample_rate:
        return Waveform(mono, wave.sample_rate)
    n_out = int(round(mono.shape[0] * target_sr / wave.sample_rate))
    resampled = sp.resample(mono, n_out).astype(np.float32)
    return Waveform(resampled, target_sr)


def to_stereo_duplicated(wave: Waveform) -> Waveform:
    mono = wave.mono()
    stereo = np.stack([mono, mono], axis=1)
    return Waveform(stereo, wave.sample_rate)


def to_stereo_independent(wave: Waveform, seed: int = 7) -> Waveform:
    """Stereo with a quieter independent second channel (not identical)."""
    mono = wave.mono()
    rng = np.random.default_rng(seed)
    other = 0.25 * rng.standard_normal(mono.shape[0]).astype(np.float32)
    nyq = wave.sample_rate / 2.0
    sos = sp.butter(2, [400.0 / nyq, min(3500.0 / nyq, 0.99)], btype="band", output="sos")
    other = sp.sosfilt(sos, other).astype(np.float32)
    return Waveform(np.stack([mono, other], axis=1), wave.sample_rate)


def add_noise_bed(
    wave: Waveform,
    *,
    kind: str,
    level: float = 0.18,
    seed: int = 3,
) -> Waveform:
    mono = wave.mono()
    n = mono.shape[0]
    sr = wave.sample_rate
    rng = np.random.default_rng(seed)
    bed = rng.standard_normal(n).astype(np.float32)
    nyq = sr / 2.0

    if kind == "office":
        sos = sp.butter(2, [500.0 / nyq, min(3800.0 / nyq, 0.99)], btype="band", output="sos")
        bed = sp.sosfilt(sos, bed).astype(np.float32)
        t = np.arange(n, dtype=np.float32) / sr
        bed = bed * (0.6 + 0.4 * np.sin(2.0 * np.pi * 3.0 * t))
    elif kind == "tv":
        sos = sp.butter(2, [400.0 / nyq, min(4500.0 / nyq, 0.99)], btype="band", output="sos")
        bed = sp.sosfilt(sos, bed).astype(np.float32)
        t = np.arange(n, dtype=np.float32) / sr
        bed = bed * (0.55 + 0.45 * np.sin(2.0 * np.pi * 2.5 * t))
    elif kind == "road":
        sos = sp.butter(2, [120.0 / nyq, min(1600.0 / nyq, 0.99)], btype="band", output="sos")
        rumble = sp.sosfilt(sos, bed).astype(np.float32)
        bed = 0.7 * rumble + 0.3 * rng.standard_normal(n).astype(np.float32)
    elif kind == "wind":
        # Low-frequency whoosh with slow modulation
        sos = sp.butter(2, min(800.0 / nyq, 0.99), btype="low", output="sos")
        bed = sp.sosfilt(sos, bed).astype(np.float32)
        t = np.arange(n, dtype=np.float32) / sr
        bed = bed * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.35 * t))
    elif kind == "static":
        bed = np.diff(bed, prepend=bed[:1]).astype(np.float32)
        sos = sp.butter(2, [2500.0 / nyq, 0.95], btype="band", output="sos")
        bed = sp.sosfilt(sos, bed).astype(np.float32)
        # Impulsive gating
        gate = np.zeros(n, dtype=np.float32)
        burst = max(48, int(0.006 * sr))
        for start in range(0, n - burst, int(0.05 * sr)):
            gate[start : start + burst] = 1.0
        bed = bed * gate
    else:
        raise ValueError(f"Unknown noise kind: {kind}")

    peak = float(np.max(np.abs(mono)) + 1e-12)
    speech = (0.55 * mono / peak).astype(np.float32)
    bed_peak = float(np.max(np.abs(bed)) + 1e-12)
    mixed = speech + level * (bed / bed_peak)
    return Waveform(np.clip(mixed, -1.0, 1.0).astype(np.float32), sr)


def insert_dropouts(
    wave: Waveform,
    *,
    dropout_ms: float = 40.0,
    count: int = 4,
    seed: int = 5,
) -> Waveform:
    mono = wave.mono().copy()
    sr = wave.sample_rate
    width = max(1, int(dropout_ms * sr / 1000.0))
    rng = np.random.default_rng(seed)
    for _ in range(count):
        if mono.shape[0] <= width + 2:
            break
        start = int(rng.integers(0, mono.shape[0] - width))
        mono[start : start + width] = 0.0
    return Waveform(mono, sr)


def insert_dead_air(wave: Waveform, dead_seconds: float = 5.0) -> Waveform:
    mono = wave.mono()
    sr = wave.sample_rate
    mid = mono.shape[0] // 2
    silence = np.zeros(int(dead_seconds * sr), dtype=np.float32)
    out = np.concatenate([mono[:mid], silence, mono[mid:]]).astype(np.float32)
    return Waveform(out, sr)


def conversational_pause_variant(
    duration_s: float = 7.0,
    sample_rate: int = 16000,
    pause_s: float = 1.4,
) -> Waveform:
    parts: list[np.ndarray] = [speech_like_base(1.0, sample_rate).mono()]
    remaining = duration_s - 1.0
    while remaining > 1.2:
        parts.append(np.zeros(int(min(pause_s, remaining - 1.0) * sample_rate), dtype=np.float32))
        parts.append(speech_like_base(1.0, sample_rate).mono())
        remaining -= pause_s + 1.0
    return Waveform(np.concatenate(parts).astype(np.float32), sample_rate)


def speaker_overlap_variant(duration_s: float = 3.5, sample_rate: int = 16000) -> Waveform:
    n = int(duration_s * sample_rate)
    a = speech_like_base(duration_s, sample_rate, burst_hz=140.0).mono()
    rng = np.random.default_rng(9)
    b = rng.standard_normal(n).astype(np.float32)
    nyq = sample_rate / 2.0
    sos = sp.butter(3, [300.0 / nyq, min(3400.0 / nyq, 0.99)], btype="band", output="sos")
    b = sp.sosfilt(sos, b).astype(np.float32)
    gate = np.zeros(n, dtype=np.float32)
    burst = int(0.15 * sample_rate)
    gap = int(0.08 * sample_rate)
    t = int(0.2 * sample_rate)
    while t < n - burst:
        gate[t : t + burst] = 1.0
        t += burst + gap
    b = 0.55 * b * gate
    a = 0.5 * a / (np.max(np.abs(a)) + 1e-12)
    return Waveform((a + b).astype(np.float32), sample_rate)


def emotional_burst_near_boundary(
    duration_s: float = 6.0,
    sample_rate: int = 16000,
    segment_hint_s: float = 3.0,
) -> Waveform:
    """
    Quiet speech with a short high-energy burst near a likely segment boundary.

    Used for stability checks — not labeled as a particular emotion.
    """
    base = speech_like_base(duration_s, sample_rate, burst_hz=160.0).mono()
    base = (0.35 * base / (np.max(np.abs(base)) + 1e-12)).astype(np.float32)
    burst_len = int(0.35 * sample_rate)
    start = int(segment_hint_s * sample_rate) - burst_len // 2
    start = max(0, min(base.shape[0] - burst_len, start))
    t = np.arange(burst_len, dtype=np.float32) / sample_rate
    # Higher pitch + amplitude burst (prosody spike near boundary)
    burst = (0.85 * np.hanning(burst_len) * np.sin(2.0 * np.pi * 320.0 * t)).astype(np.float32)
    out = base.copy()
    out[start : start + burst_len] += burst
    return Waveform(np.clip(out, -1.0, 1.0).astype(np.float32), sample_rate)


def compression_artifacts(wave: Waveform, bitrate_k: int = 24) -> Waveform:
    """Round-trip through low-bitrate MP3 to inject compression artifacts."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        src = tmp_path / "src.wav"
        mp3 = tmp_path / "low.mp3"
        out = tmp_path / "out.wav"
        write_audio(src, Waveform(wave.mono(), wave.sample_rate))
        _ffmpeg_encode(src, mp3, codec="libmp3lame", extra=["-b:a", f"{bitrate_k}k"])
        _ffmpeg_decode_to_wav(mp3, out, sample_rate=wave.sample_rate)
        samples, sr = sf.read(str(out), dtype="float32", always_2d=False)
        return Waveform(_ensure_float(samples), int(sr))


def encode_with_codec(
    wave: Waveform,
    path: Path,
    *,
    codec: str,
) -> Path:
    """
    Write wave via codec.

    codec: wav | mp3 | ogg
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src.wav"
        write_audio(src, Waveform(wave.mono(), wave.sample_rate))
        if codec == "wav":
            write_audio(path, Waveform(wave.mono(), wave.sample_rate))
            return path
        if codec == "mp3":
            _ffmpeg_encode(src, path, codec="libmp3lame", extra=["-q:a", "4"])
            return path
        if codec == "ogg":
            # Prefer Opus-in-Ogg; many builds lack libvorbis.
            _ffmpeg_encode(src, path, codec="libopus", extra=["-b:a", "64k"])
            return path
        raise ValueError(f"Unsupported codec: {codec}")


def _ffmpeg_encode(src: Path, dst: Path, *, codec: str, extra: list[str] | None = None) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-c:a",
        codec,
        *(extra or []),
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def _ffmpeg_decode_to_wav(src: Path, dst: Path, *, sample_rate: int) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


TransformFn = Callable[[Waveform], Waveform]
