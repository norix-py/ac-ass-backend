from pathlib import Path

import numpy as np
import pytest

from app.audio.errors import AudioDecodeError
from app.audio.ingest import load_audio_clip
from app.audio.probe import probe_source
from app.audio.segment import SegmentConfig, segment_clip, segment_covers_time
from app.config.settings import Settings
from audio_fixtures import (
    clipped_waveform,
    low_volume_signal,
    make_fixture_set,
    silence,
    sine_wave,
    speech_like_bursts,
    white_noise,
    write_wav,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        artifacts_dir=tmp_path,
        analysis_sample_rate=16000,
        segment_enabled=True,
        segment_max_duration_seconds=1.0,
        segment_hop_seconds=0.5,
        segment_min_duration_seconds=0.2,
        segment_boundary_guard_seconds=0.1,
    )


def test_load_preserves_original_and_builds_mono_float(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "sine.wav", sine_wave(0.5, sample_rate=22050), 22050)
    before = path.read_bytes()
    clip = load_audio_clip(path, settings=_settings(tmp_path), target_sample_rate=16000)
    after = path.read_bytes()
    assert before == after
    assert clip.original_filename == "sine.wav"
    assert clip.sample_rate == 16000
    assert clip.samples.dtype == np.float32
    assert clip.samples.ndim == 1
    assert clip.duration_seconds == pytest.approx(0.5, abs=0.02)
    assert clip.peak_amplitude > 0.4
    assert clip.rms > 0.1
    assert clip.source.source_sample_rate == 22050


def test_stereo_is_mixed_to_mono(tmp_path: Path) -> None:
    left = sine_wave(0.25, amplitude=0.4)
    right = sine_wave(0.25, freq_hz=880.0, amplitude=0.2)
    stereo = np.stack([left, right], axis=1)
    path = write_wav(tmp_path / "stereo.wav", stereo, 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    # Analysis mix is mono, but independent channel data is preserved for speakers.
    assert clip.samples.ndim == 1
    assert clip.source.channels == 2
    assert clip.channels_analysis == 2
    assert clip.as_multichannel() is not None
    assert clip.as_multichannel().shape[1] == 2


def test_probe_records_codec_and_rate(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "noise.wav", white_noise(0.3), 16000)
    meta = probe_source(path)
    assert meta.source_sample_rate == 16000
    assert meta.channels == 1
    assert meta.duration_seconds == pytest.approx(0.3, abs=0.05)
    assert meta.container is not None


def test_empty_and_missing_decode_gracefully(tmp_path: Path) -> None:
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(AudioDecodeError) as empty_exc:
        load_audio_clip(empty, settings=_settings(tmp_path))
    assert empty_exc.value.code == "empty_file"

    missing = tmp_path / "missing.wav"
    with pytest.raises(AudioDecodeError) as missing_exc:
        load_audio_clip(missing, settings=_settings(tmp_path))
    assert missing_exc.value.code == "file_not_found"


def test_corrupt_bytes_decode_failure(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.wav"
    bad.write_bytes(b"not-a-real-wav-file")
    with pytest.raises(AudioDecodeError) as exc:
        load_audio_clip(bad, settings=_settings(tmp_path))
    assert exc.value.code in {"decode_failed", "ffmpeg_missing"}
    assert exc.value.original_filename == "corrupt.wav"


def test_fixture_set_loads(tmp_path: Path) -> None:
    paths = make_fixture_set(tmp_path / "fixtures")
    required = {
        "silence.wav",
        "sine.wav",
        "white_noise.wav",
        "speech_like.wav",
        "clipped.wav",
        "low_volume.wav",
        "clean_telephony.wav",
        "tv_behind_speech.wav",
        "sharp_static.wav",
        "office_chatter.wav",
        "road_noise.wav",
        "conversational_pauses.wav",
        "genuine_dead_air.wav",
        "speaker_overlap.wav",
        "independent_stereo_overlap.wav",
    }
    assert required.issubset(set(paths))
    for name in required:
        clip = load_audio_clip(paths[name], settings=_settings(tmp_path))
        assert clip.original_filename == name
        assert clip.num_samples > 0


def test_segmentation_overlap_and_timestamps(tmp_path: Path) -> None:
    # 2.4s clip with 1.0s windows and 0.5s hop => overlap 0.5s
    path = write_wav(tmp_path / "long.wav", speech_like_bursts(2.4), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    config = SegmentConfig(
        enabled=True,
        max_duration_seconds=1.0,
        hop_seconds=0.5,
        min_duration_seconds=0.2,
        boundary_guard_seconds=0.1,
    )
    segments = segment_clip(clip, config)
    assert len(segments) >= 3
    assert segments[0].start_seconds == pytest.approx(0.0, abs=1e-6)
    assert segments[0].end_seconds > segments[0].start_seconds
    # Overlap: second segment starts before first ends (with guard expansion).
    assert segments[1].start_seconds < segments[0].end_seconds
    for seg in segments:
        assert seg.clip_original_filename == "long.wav"
        assert seg.end_seconds <= clip.duration_seconds + 1e-6
        assert seg.num_samples == len(seg.samples)


def test_boundary_guard_covers_short_event(tmp_path: Path) -> None:
    sr = 16000
    duration = 2.2
    wave = silence(duration, sr)
    # Short burst exactly at a nominal window boundary (t=1.0s with hop=1.0, window=1.0)
    burst = sine_wave(0.05, sr, amplitude=0.6)
    start = int(1.0 * sr)
    wave[start : start + burst.size] = burst
    path = write_wav(tmp_path / "edge_event.wav", wave, sr)
    clip = load_audio_clip(path, settings=_settings(tmp_path))

    no_guard = segment_clip(
        clip,
        SegmentConfig(
            enabled=True,
            max_duration_seconds=1.0,
            hop_seconds=1.0,
            min_duration_seconds=0.2,
            boundary_guard_seconds=0.0,
        ),
    )
    with_guard = segment_clip(
        clip,
        SegmentConfig(
            enabled=True,
            max_duration_seconds=1.0,
            hop_seconds=1.0,
            min_duration_seconds=0.2,
            boundary_guard_seconds=0.15,
        ),
    )
    event_t = 1.0
    # With hop == window and no overlap, adjacent segments meet at the boundary.
    # Guard expands coverage so the short burst is present with energy in a segment.
    assert segment_covers_time(with_guard, event_t)
    energies = [
        float(np.sqrt(np.mean(np.square(seg.as_float32()))))
        for seg in with_guard
        if seg.start_seconds - 1e-6 <= event_t <= seg.end_seconds + 1e-6
    ]
    assert energies and max(energies) > 0.01
    assert len(with_guard) >= len(no_guard) or with_guard[0].duration_seconds >= no_guard[0].duration_seconds


def test_short_clip_is_single_segment(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "short.wav", low_volume_signal(0.4), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    segments = segment_clip(
        clip,
        SegmentConfig(enabled=True, max_duration_seconds=30.0, hop_seconds=15.0),
    )
    assert len(segments) == 1
    assert segments[0].start_seconds == 0.0


def test_clipped_and_silence_metadata(tmp_path: Path) -> None:
    clipped_path = write_wav(tmp_path / "clipped.wav", clipped_waveform(0.5), 16000)
    silence_path = write_wav(tmp_path / "silence.wav", silence(0.5), 16000)
    clipped = load_audio_clip(clipped_path, settings=_settings(tmp_path))
    silent = load_audio_clip(silence_path, settings=_settings(tmp_path))
    assert clipped.peak_amplitude == pytest.approx(1.0, abs=1e-3)
    assert silent.peak_amplitude == pytest.approx(0.0, abs=1e-6)
    assert silent.rms == pytest.approx(0.0, abs=1e-6)
