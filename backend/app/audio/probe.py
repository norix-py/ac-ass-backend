"""Source metadata probing via ffprobe, with a lightweight WAV fallback."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import soundfile as sf

from app.audio.models import SourceMetadata


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def probe_source(path: Path) -> SourceMetadata:
    """Inspect the original file without decoding the full stream when possible."""
    if shutil.which("ffprobe") is not None:
        try:
            return _probe_ffprobe(path)
        except Exception:
            pass
    return _probe_soundfile(path)


def _probe_ffprobe(path: Path) -> SourceMetadata:
    command = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "ffprobe failed")

    payload = json.loads(completed.stdout)
    streams = payload.get("streams") or []
    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    fmt = payload.get("format") or {}

    sample_rate = None
    channels = None
    codec = None
    if audio:
        codec = audio.get("codec_name")
        if audio.get("sample_rate"):
            sample_rate = int(float(audio["sample_rate"]))
        if audio.get("channels") is not None:
            channels = int(audio["channels"])

    duration = None
    if fmt.get("duration") is not None:
        duration = float(fmt["duration"])
    elif audio and audio.get("duration") is not None:
        duration = float(audio["duration"])

    bit_rate = None
    if fmt.get("bit_rate") is not None:
        bit_rate = int(fmt["bit_rate"])

    container = fmt.get("format_name")
    if isinstance(container, str) and "," in container:
        # ffprobe often returns "wav,mp3,..." — keep the first token.
        container = container.split(",")[0]

    return SourceMetadata(
        container=container,
        codec=codec,
        source_sample_rate=sample_rate,
        channels=channels,
        bit_rate=bit_rate,
        duration_seconds=duration,
        probe_tool="ffprobe",
    )


def _probe_soundfile(path: Path) -> SourceMetadata:
    info = sf.info(str(path))
    return SourceMetadata(
        container=info.format.lower() if info.format else path.suffix.lstrip(".").lower() or None,
        codec=info.subtype.lower() if info.subtype else None,
        source_sample_rate=int(info.samplerate),
        channels=int(info.channels),
        bit_rate=None,
        duration_seconds=float(info.duration),
        probe_tool="soundfile",
    )
