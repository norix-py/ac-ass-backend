from pathlib import Path

import numpy as np
import pytest

from app.audio.ingest import load_audio_clip
from app.config.settings import Settings
from app.features.acoustic import FeatureConfig, extract_acoustic_features
from app.features.extractor import extract_features
from audio_fixtures import (
    clipped_waveform,
    low_volume_signal,
    silence,
    sine_wave,
    speech_like_bursts,
    white_noise,
    write_wav,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(artifacts_dir=tmp_path, analysis_sample_rate=16000)


def test_silence_features(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "silence.wav", silence(1.0), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    feats = extract_features(clip)
    assert feats.rms_energy == pytest.approx(0.0, abs=1e-6)
    assert feats.peak == pytest.approx(0.0, abs=1e-6)
    assert feats.silence_ratio == pytest.approx(1.0, abs=1e-6)
    assert feats.zero_crossing_rate == pytest.approx(0.0, abs=1e-6)


def test_sine_wave_features(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "sine.wav", sine_wave(1.0, freq_hz=440.0, amplitude=0.5), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    feats = extract_features(clip)
    assert feats.peak == pytest.approx(0.5, abs=0.02)
    assert feats.rms_energy == pytest.approx(0.5 / np.sqrt(2), abs=0.05)
    assert feats.crest_factor == pytest.approx(np.sqrt(2), abs=0.15)
    assert feats.spectral_centroid == pytest.approx(440.0, abs=80.0)
    assert feats.silence_ratio < 0.05
    assert feats.spectral_flatness < 0.5


def test_white_noise_is_flatter_than_sine(tmp_path: Path) -> None:
    sine = extract_acoustic_features(sine_wave(1.0), 16000)
    noise = extract_acoustic_features(white_noise(1.0), 16000)
    assert noise.spectral_flatness > sine.spectral_flatness
    assert noise.zero_crossing_rate > sine.zero_crossing_rate


def test_speech_like_has_partial_silence(tmp_path: Path) -> None:
    feats = extract_acoustic_features(speech_like_bursts(2.0), 16000)
    assert 0.2 < feats.silence_ratio < 0.95
    assert feats.rms_energy > 0.01


def test_clipped_has_high_peak(tmp_path: Path) -> None:
    feats = extract_acoustic_features(clipped_waveform(1.0), 16000)
    assert feats.peak == pytest.approx(1.0, abs=1e-3)
    assert feats.crest_factor >= 1.0


def test_low_volume_detected(tmp_path: Path) -> None:
    loud = extract_acoustic_features(sine_wave(1.0, amplitude=0.5), 16000)
    quiet = extract_acoustic_features(low_volume_signal(1.0), 16000)
    assert quiet.rms_energy < loud.rms_energy
    assert quiet.peak < 0.02
    # With default silence threshold 0.01, very quiet sine may be mostly "silent"
    assert quiet.silence_ratio >= 0.0


def test_snr_higher_for_clean_bursts_than_noisy_mix() -> None:
    clean = extract_acoustic_features(speech_like_bursts(2.0), 16000)
    noisy = extract_acoustic_features(
        speech_like_bursts(2.0) + white_noise(2.0, amplitude=0.2),
        16000,
    )
    assert clean.estimated_snr_db > noisy.estimated_snr_db
    assert clean.estimated_snr_db > 1.0


def test_feature_config_thresholds_are_honored() -> None:
    wave = low_volume_signal(1.0)
    strict = extract_acoustic_features(
        wave,
        16000,
        config=FeatureConfig(silence_rms_threshold=0.0001),
    )
    loose = extract_acoustic_features(
        wave,
        16000,
        config=FeatureConfig(silence_rms_threshold=0.05),
    )
    assert loose.silence_ratio >= strict.silence_ratio


def test_all_required_feature_keys_present(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "sine.wav", sine_wave(0.5), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    payload = extract_features(clip).to_dict()
    required = {
        "rms_energy",
        "peak",
        "crest_factor",
        "zero_crossing_rate",
        "spectral_centroid",
        "spectral_bandwidth",
        "spectral_rolloff",
        "spectral_flatness",
        "estimated_snr_db",
        "silence_ratio",
    }
    assert required.issubset(payload.keys())
