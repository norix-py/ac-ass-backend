"""Generic regression fixtures for non-emotion detectors (not trial-filename specific)."""

from pathlib import Path

import numpy as np
import pytest

from app.audio.ingest import load_audio_clip
from app.config.settings import Settings
from app.domain.schema import AudioQuality, BackgroundNoiseSeverity
from app.inference.non_emotion.pipeline import NonEmotionAnalyzer
from app.inference.non_emotion.thresholds import NORMALIZED_NOISE_TYPES, NonEmotionThresholds
from audio_fixtures import (
    bandlimited_telephony_speech,
    clipped_waveform,
    conversational_pauses,
    genuine_dead_air,
    independent_stereo_overlap,
    office_chatter_bed,
    road_noise_bed,
    sharp_static_interference,
    speaker_overlap_mix,
    television_behind_speech,
    write_wav,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(artifacts_dir=tmp_path, analysis_sample_rate=16000)


def _analyze(tmp_path: Path, wave: np.ndarray, name: str = "x.wav"):
    path = write_wav(tmp_path / name, wave, 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    return NonEmotionAnalyzer(thresholds=NonEmotionThresholds()).analyze(clip), clip


def test_clean_telephony_speech_is_clear_without_noise_or_silence(tmp_path: Path) -> None:
    result, _ = _analyze(tmp_path, bandlimited_telephony_speech(3.0), "tel.wav")
    assert result.noise.present is False
    assert result.quality.quality is AudioQuality.CLEAR
    assert result.silence.present is False
    # Ordinary telephony bandwidth must not be treated as muffling alone
    assert "muffling" not in (result.evidence["quality"].get("quality_reasons") or "")


def test_television_behind_speech_marks_noise_present(tmp_path: Path) -> None:
    result, _ = _analyze(tmp_path, television_behind_speech(3.5), "tv.wav")
    assert result.noise.present is True
    assert result.noise.severity is not BackgroundNoiseSeverity.NONE
    # Type may be television or unspecified — never invent a wrong confident type
    assert result.noise.noise_type in {
        "TV",
        "television",  # legacy alias tolerance in older dumps
        "unspecified background noise",
        *NORMALIZED_NOISE_TYPES,
    }


def test_sharp_static_marks_noise_present(tmp_path: Path) -> None:
    result, _ = _analyze(tmp_path, sharp_static_interference(3.5), "static.wav")
    assert result.noise.present is True
    assert result.noise.noise_type in {
        "sharp static",
        "unspecified background noise",
        *NORMALIZED_NOISE_TYPES,
    }


def test_office_chatter_and_road_noise_presence(tmp_path: Path) -> None:
    chatter, _ = _analyze(tmp_path, office_chatter_bed(3.0), "chatter.wav")
    road, _ = _analyze(tmp_path, road_noise_bed(3.0), "road.wav")
    assert chatter.noise.present is True
    assert road.noise.present is True
    assert road.noise.severity is not BackgroundNoiseSeverity.NONE


def test_ordinary_conversational_pauses_not_long_silence(tmp_path: Path) -> None:
    result, _ = _analyze(tmp_path, conversational_pauses(7.0, pause_s=1.5), "pauses.wav")
    assert result.silence.present is False
    assert (result.silence.longest_gap_seconds or 0) < 4.0


def test_genuine_mid_call_dead_air_flags_long_silence(tmp_path: Path) -> None:
    result, _ = _analyze(tmp_path, genuine_dead_air(14.0, dead_s=6.0), "dead.wav")
    assert result.silence.present is True
    assert (result.silence.longest_gap_seconds or 0) >= 5.0


def test_many_short_pauses_do_not_sum_to_long_silence(tmp_path: Path) -> None:
    # Ten 0.4s pauses — total silence is large, but no contiguous dead-air
    sr = 16000
    parts = []
    for _ in range(10):
        parts.append(bandlimited_telephony_speech(0.5, sr)[: int(0.5 * sr)])
        parts.append(np.zeros(int(0.4 * sr), dtype=np.float32))
    wave = np.concatenate(parts)
    result, _ = _analyze(tmp_path, wave, "shorts.wav")
    assert result.silence.present is False


def test_speaker_overlap_mono_mix(tmp_path: Path) -> None:
    result, _ = _analyze(tmp_path, speaker_overlap_mix(3.5), "ov.wav")
    # Residual simultaneous-speech proxy should fire on competing sources
    assert result.overlap.present is True or float(
        result.evidence["overlap"].get("overlap_score") or 0
    ) >= 0.35


def test_independent_stereo_overlap(tmp_path: Path) -> None:
    result, clip = _analyze(tmp_path, independent_stereo_overlap(2.5), "stereo_ov.wav")
    assert clip.as_multichannel() is not None
    assert result.overlap.present is True
    assert result.evidence["overlap"].get("channel_independent") is True


def test_clipped_audio_impairs_quality(tmp_path: Path) -> None:
    result, _ = _analyze(tmp_path, clipped_waveform(1.2), "clip.wav")
    assert result.quality.quality in {
        AudioQuality.SLIGHTLY_IMPAIRED,
        AudioQuality.SEVERELY_IMPAIRED,
    }
    assert "clipping" in ",".join(result.quality.reasons)
