"""Decode source audio into a canonical analysis representation.

The original file is never modified. The primary analysis mix is mono float32;
when the source is multichannel, channel streams are also preserved so speaker
separation can use independent channels without collapsing them first.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
from scipy import signal

from app.audio.errors import AudioDecodeError
from app.audio.models import AudioClip, SourceMetadata
from app.audio.probe import ffmpeg_available, probe_source
from app.config.settings import Settings, get_settings


def load_audio_clip(
    path: Path,
    *,
    original_filename: str | None = None,
    settings: Settings | None = None,
    target_sample_rate: int | None = None,
) -> AudioClip:
    """
    Load an audio file into the canonical analysis representation.

    - Original bytes on disk are left untouched.
    - Analysis stream is mono float32 at the configured sample rate.
    - Peak/RMS are measured on the analysis stream (not used as emotion signals).
    """
    settings = settings or get_settings()
    path = path.resolve()
    filename = original_filename or path.name
    target_sr = target_sample_rate or settings.analysis_sample_rate

    if not path.is_file():
        raise AudioDecodeError(
            f"Audio file not found: {path}",
            code="file_not_found",
            original_filename=filename,
        )
    if path.stat().st_size <= 0:
        raise AudioDecodeError(
            "Audio file is empty.",
            code="empty_file",
            original_filename=filename,
        )

    started = perf_counter()
    try:
        source = probe_source(path)
    except Exception as exc:  # noqa: BLE001 - probe failure should still try decode
        source = SourceMetadata(probe_tool="failed")
        probe_error = str(exc)
    else:
        probe_error = None

    try:
        samples, sample_rate, multichannel = _decode_analysis_streams(
            path, target_sr=target_sr, filename=filename
        )
    except AudioDecodeError:
        raise
    except Exception as exc:  # noqa: BLE001
        detail = probe_error or str(exc)
        raise AudioDecodeError(
            f"Failed to decode audio: {detail}",
            code="decode_failed",
            original_filename=filename,
        ) from exc

    if samples.size == 0:
        raise AudioDecodeError(
            "Decoded waveform is empty.",
            code="empty_waveform",
            original_filename=filename,
        )

    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
    duration = float(samples.shape[0] / sample_rate)
    decode_ms = (perf_counter() - started) * 1000.0

    if source.duration_seconds is None:
        source = source.model_copy(update={"duration_seconds": duration})

    channels_analysis = 1
    if multichannel is not None and getattr(multichannel, "ndim", 0) == 2:
        channels_analysis = int(multichannel.shape[1])

    return AudioClip(
        original_filename=filename,
        source_path=path,
        sample_rate=sample_rate,
        samples=samples,
        duration_seconds=duration,
        channels_analysis=channels_analysis,
        peak_amplitude=peak,
        rms=rms,
        source=source,
        decode_ms=decode_ms,
        multichannel_samples=multichannel,
    )


def decode_audio(path: Path, original_filename: str) -> AudioClip:
    """Compatibility wrapper used by earlier stubs."""
    return load_audio_clip(path, original_filename=original_filename)


def _decode_analysis_streams(
    path: Path,
    *,
    target_sr: int,
    filename: str,
) -> tuple[np.ndarray, int, np.ndarray | None]:
    """
    Decode to mono analysis mix AND preserve multichannel when available.

    Does not collapse speaker-bearing channel information before returning.
    """
    suffix = path.suffix.lower()
    if suffix in {".wav", ".flac", ".ogg"}:
        try:
            return _decode_with_soundfile_streams(path, target_sr=target_sr)
        except Exception:
            if not ffmpeg_available():
                raise

    if ffmpeg_available():
        # FFmpeg path currently yields mono; still return mono + None multichannel.
        mono, sr = _decode_with_ffmpeg(path, target_sr=target_sr, filename=filename)
        return mono, sr, None

    try:
        return _decode_with_soundfile_streams(path, target_sr=target_sr)
    except Exception as exc:
        raise AudioDecodeError(
            "FFmpeg/ffprobe is required to decode this format and is not available.",
            code="ffmpeg_missing",
            original_filename=filename,
        ) from exc


def _decode_to_mono_float32(
    path: Path,
    *,
    target_sr: int,
    filename: str,
) -> tuple[np.ndarray, int]:
    mono, sr, _multi = _decode_analysis_streams(path, target_sr=target_sr, filename=filename)
    return mono, sr


def _decode_with_soundfile_streams(
    path: Path, *, target_sr: int
) -> tuple[np.ndarray, int, np.ndarray | None]:
    data, source_sr = sf.read(str(path), always_2d=True, dtype="float32")
    multi = None
    if data.ndim == 2 and data.shape[1] >= 2:
        multi = data
        if int(source_sr) != target_sr:
            cols = [
                _resample(data[:, c], int(source_sr), target_sr) for c in range(data.shape[1])
            ]
            multi = np.stack(cols, axis=1).astype(np.float32, copy=False)
        multi = np.ascontiguousarray(multi, dtype=np.float32)
    mono = _to_mono(data)
    if int(source_sr) != target_sr:
        mono = _resample(mono, int(source_sr), target_sr)
    return np.ascontiguousarray(mono, dtype=np.float32), target_sr, multi


def _decode_with_soundfile(path: Path, *, target_sr: int) -> tuple[np.ndarray, int]:
    mono, sr, _ = _decode_with_soundfile_streams(path, target_sr=target_sr)
    return mono, sr


def _decode_with_ffmpeg(path: Path, *, target_sr: int, filename: str) -> tuple[np.ndarray, int]:
    """Decode via FFmpeg to a temporary WAV analysis copy; original remains untouched."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioDecodeError(
            "FFmpeg is not installed.",
            code="ffmpeg_missing",
            original_filename=filename,
        )

    with tempfile.TemporaryDirectory(prefix="autoace-decode-") as tmp:
        out_path = Path(tmp) / "analysis.wav"
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-c:a",
            "pcm_f32le",
            str(out_path),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0 or not out_path.is_file() or out_path.stat().st_size <= 0:
            message = completed.stderr.strip() or "FFmpeg failed to decode the file."
            raise AudioDecodeError(
                message,
                code="decode_failed",
                original_filename=filename,
            )
        data, sr = sf.read(str(out_path), always_2d=True, dtype="float32")
        mono = _to_mono(data)
        return np.ascontiguousarray(mono, dtype=np.float32), int(sr)


def _to_mono(data: np.ndarray) -> np.ndarray:
    if data.ndim == 1:
        return data.astype(np.float32, copy=False)
    if data.shape[1] == 1:
        return data[:, 0].astype(np.float32, copy=False)
    # Average channels; keep energy scale reasonable for telephony stereo.
    return np.mean(data, axis=1).astype(np.float32)


def _resample(samples: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    if source_sr == target_sr:
        return samples.astype(np.float32, copy=False)
    gcd = np.gcd(source_sr, target_sr)
    up = target_sr // gcd
    down = source_sr // gcd
    resampled = signal.resample_poly(samples, up, down)
    return np.ascontiguousarray(resampled, dtype=np.float32)
