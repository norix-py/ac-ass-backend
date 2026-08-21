"""Tests for rigorous non-emotion analysis (noise/quality/overlap/silence)."""

from pathlib import Path

import numpy as np
import pytest

from app.audio.ingest import load_audio_clip
from app.config.settings import Settings
from app.domain.schema import AudioQuality, BackgroundNoiseSeverity, EmotionalTone
from app.inference.baseline_v1.provider import BaselineV1Provider
from app.inference.non_emotion.events import EventHint, HeuristicEventClassifier, StubEventClassifier
from app.inference.non_emotion.pipeline import NonEmotionAnalyzer
from app.inference.non_emotion.thresholds import NORMALIZED_NOISE_TYPES, NonEmotionThresholds
from app.inference.non_emotion.vad import run_vad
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


def _analyzer(**kwargs) -> NonEmotionAnalyzer:
    thr = kwargs.pop("thresholds", NonEmotionThresholds())
    return NonEmotionAnalyzer(thresholds=thr, **kwargs)


def test_vad_separates_speech_like_from_silence() -> None:
    sr = 16000
    wave = np.concatenate([silence(0.5, sr), speech_like_bursts(1.0, sr), silence(0.5, sr)])
    vad = run_vad(wave, sr)
    assert vad.speech_ratio > 0.15
    assert vad.nonspeech_ratio > 0.15
    assert vad.longest_nonspeech_seconds >= 0.3


def test_white_noise_marks_background_noise_not_from_emotion(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "noise.wav", white_noise(2.0, amplitude=0.35), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    result = _analyzer(
        thresholds=NonEmotionThresholds(event_enabled=True, event_engine="heuristic"),
    ).analyze(clip)
    assert result.noise.present is True
    assert result.noise.severity is not BackgroundNoiseSeverity.NONE
    assert result.noise.noise_type in {*NORMALIZED_NOISE_TYPES, "unspecified background noise"}
    assert result.evidence["noise"]["noise_from_emotion"] is False


def test_clean_sine_is_not_background_noise(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "sine.wav", sine_wave(1.5, amplitude=0.4), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    result = _analyzer().analyze(clip)
    assert result.noise.present is False
    assert result.noise.noise_type == ""
    assert result.noise.severity is BackgroundNoiseSeverity.NONE


def test_noise_type_not_forced_when_event_confidence_low(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "noise.wav", white_noise(1.5, amplitude=0.3), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    analyzer = _analyzer(
        thresholds=NonEmotionThresholds(
            event_enabled=True,
            noise_type_min_confidence=0.95,
            noise_unspecified_label="unspecified background noise",
        ),
        event_classifier=StubEventClassifier(EventHint("music", 0.2, "stub")),
    )
    result = analyzer.analyze(clip)
    if result.noise.present:
        assert result.noise.noise_type == "unspecified background noise"


def test_event_stub_can_supply_normalized_type(tmp_path: Path) -> None:
    # Mix speech bursts with noise so VAD sees nonspeech energy
    sr = 16000
    wave = speech_like_bursts(1.0, sr) + 0.25 * white_noise(1.0, sr)
    path = write_wav(tmp_path / "mix.wav", wave.astype(np.float32), sr)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    analyzer = _analyzer(
        thresholds=NonEmotionThresholds(
            noise_nonspeech_rms_ratio=0.15,
            noise_min_nonspeech_ratio=0.05,
            noise_type_min_confidence=0.4,
        ),
        event_classifier=StubEventClassifier(EventHint("keyboard typing", 0.7, "stub")),
    )
    result = analyzer.analyze(clip)
    if result.noise.present:
        assert result.noise.noise_type == "keyboard typing"


def test_clipped_impairs_quality_without_requiring_noise(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "clipped.wav", clipped_waveform(1.0), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    result = _analyzer().analyze(clip)
    assert result.quality.quality in {
        AudioQuality.SLIGHTLY_IMPAIRED,
        AudioQuality.SEVERELY_IMPAIRED,
    }
    assert "clipping" in ",".join(result.quality.reasons)
    # Quality must not automatically invent background noise.
    # (clipped sine may or may not have nonspeech regions; presence is independent)
    assert result.evidence["quality"]["quality_from_noise_present"] is False
    assert result.evidence["quality"]["quality_from_emotion"] is False


def test_low_volume_quality_not_emotion(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "quiet.wav", low_volume_signal(1.0), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    pred, evidence = BaselineV1Provider().analyze(clip, include_evidence=True)
    assert pred.emotional_tone is EmotionalTone.NEUTRAL
    assert evidence is not None
    assert "non_emotion" in evidence.to_debug_dict()


def test_ordinary_pauses_not_long_silence(tmp_path: Path) -> None:
    sr = 16000
    # speech - 1.5s pause - speech  (conversational turn-taking)
    wave = np.concatenate(
        [speech_like_bursts(1.2, sr), silence(1.5, sr), speech_like_bursts(1.2, sr)]
    )
    path = write_wav(tmp_path / "pause.wav", wave, sr)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    result = _analyzer(
        thresholds=NonEmotionThresholds(
            silence_absolute_seconds=4.0,
            silence_conversational_pause_seconds=2.0,
            silence_min_call_seconds=6.0,
            silence_ignore_edge_seconds=0.3,
        )
    ).analyze(clip)
    assert result.silence.present is False


def test_long_dead_air_flags_silence(tmp_path: Path) -> None:
    sr = 16000
    wave = np.concatenate(
        [
            speech_like_bursts(1.5, sr),
            silence(5.5, sr),
            speech_like_bursts(1.5, sr),
        ]
    )
    path = write_wav(tmp_path / "dead.wav", wave, sr)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    result = _analyzer(
        thresholds=NonEmotionThresholds(
            silence_absolute_seconds=5.0,
            silence_conversational_pause_seconds=2.0,
            silence_min_call_seconds=8.0,
            silence_relative_fraction=0.18,
            silence_ignore_edge_seconds=0.5,
        )
    ).analyze(clip)
    assert result.silence.present is True
    assert result.silence.longest_gap_seconds is not None
    assert result.silence.longest_gap_seconds >= 5.0


def test_overlap_detector_is_swappable(tmp_path: Path) -> None:
    from app.domain.internals import OverlapPartial

    class AlwaysOverlap:
        name = "always_overlap"

        def detect(self, wave, sample_rate, vad, *, multichannel=None):
            return OverlapPartial(present=True, confidence=0.9), {"forced": True}

    path = write_wav(tmp_path / "s.wav", speech_like_bursts(1.5), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    result = _analyzer(overlap_detector=AlwaysOverlap()).analyze(clip)
    assert result.overlap.present is True
    assert result.evidence["overlap"]["forced"] is True


def test_baseline_provider_uses_non_emotion_evidence(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "noise.wav", white_noise(1.5, amplitude=0.3), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    pred, evidence = BaselineV1Provider().analyze(clip, include_evidence=True)
    assert evidence is not None
    assert evidence.non_emotion
    assert "vad" in evidence.non_emotion
    assert pred.emotional_tone is EmotionalTone.NEUTRAL  # not inferred from noise


def test_heuristic_event_classifier_returns_normalized_or_none() -> None:
    clf = HeuristicEventClassifier()
    hint = clf.classify(white_noise(1.0, amplitude=0.4), 16000)
    if hint is not None:
        assert hint.label in NORMALIZED_NOISE_TYPES
        assert 0.0 <= hint.confidence <= 1.0
