"""Unit tests for linguistic pathway with mocked model boundaries (no downloads)."""

from pathlib import Path

import pytest

from app.audio.ingest import load_audio_clip
from app.config.settings import Settings
from app.domain.schema import EmotionalTone
from app.inference.evidence import InternalEvidence
from app.inference.linguistic.emotion_text import StubTextEmotionProvider
from app.inference.linguistic.mapping import map_source_scores
from app.inference.linguistic.models import TranscriptSegment
from app.inference.linguistic.provider import LinguisticAnalysisProvider
from app.inference.linguistic.transcription import StubTranscriptionProvider
from audio_fixtures import sine_wave, write_wav


def _settings(tmp_path: Path) -> Settings:
    return Settings(artifacts_dir=tmp_path, analysis_sample_rate=16000)


def test_map_joy_tilts_satisfied() -> None:
    evidence = map_source_scores({"joy": 0.9, "neutral": 0.1}, source_model="stub")
    assert evidence.probabilities[EmotionalTone.SATISFIED.value] > 0.5
    assert abs(sum(evidence.probabilities.values()) - 1.0) < 1e-6


def test_map_anger_tilts_upset_frustrated_not_forced_class() -> None:
    evidence = map_source_scores({"anger": 1.0})
    assert evidence.probabilities[EmotionalTone.UPSET.value] > 0.0
    assert evidence.probabilities[EmotionalTone.FRUSTRATED.value] > 0.0
    # Soft evidence — multiple classes retain mass
    assert evidence.probabilities[EmotionalTone.UPSET.value] < 1.0


def test_map_fear_tilts_distressed() -> None:
    evidence = map_source_scores({"fear": 0.8, "neutral": 0.2})
    assert evidence.probabilities[EmotionalTone.DISTRESSED.value] > 0.4


def test_map_positive_sentiment_preset() -> None:
    from app.inference.linguistic.mapping import CARDDIFF_SENTIMENT_MAP

    evidence = map_source_scores(
        {"positive": 0.7, "neutral": 0.3},
        mapping=CARDDIFF_SENTIMENT_MAP,
        mapping_name="cardiff_sentiment",
    )
    assert evidence.probabilities[EmotionalTone.SATISFIED.value] > 0.4


def test_stub_transcription_records_timestamps(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "tone.wav", sine_wave(0.5), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    asr = StubTranscriptionProvider(
        text="thank you so much for your help",
        segments=[
            TranscriptSegment(text="thank you so much", start_seconds=0.0, end_seconds=0.3),
            TranscriptSegment(text="for your help", start_seconds=0.3, end_seconds=0.5),
        ],
        latency_ms=12.5,
    )
    result = asr.transcribe(clip)
    assert result.text.startswith("thank you")
    assert result.latency_ms == 12.5
    assert result.segments[0].start_seconds == 0.0
    assert result.segments[-1].end_seconds == 0.5
    assert result.engine == "stub_transcription"


def test_linguistic_provider_returns_probabilities_not_final_class(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "tone.wav", sine_wave(0.4), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    provider = LinguisticAnalysisProvider(
        transcription=StubTranscriptionProvider(
            text="I really appreciate your patience and I'm so relieved",
            latency_ms=5.0,
        ),
        text_emotion=StubTextEmotionProvider(
            source_scores={"joy": 0.75, "neutral": 0.25},
            latency_ms=3.0,
        ),
    )
    analysis = provider.analyze(clip)
    assert analysis.transcript.text
    assert analysis.transcript.latency_ms == 5.0
    assert analysis.emotion.latency_ms == 3.0
    assert analysis.total_latency_ms >= 0.0
    probs = analysis.emotion.probabilities
    assert set(probs) == {t.value for t in EmotionalTone}
    assert probs[EmotionalTone.SATISFIED.value] > probs[EmotionalTone.DISTRESSED.value]
    # Must not collapse to a hard one-hot unless the source was already peaked.
    assert max(probs.values()) < 1.0 or probs[EmotionalTone.SATISFIED.value] >= 0.7


def test_attach_to_evidence_does_not_set_final_tone(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "tone.wav", sine_wave(0.3), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    provider = LinguisticAnalysisProvider(
        transcription=StubTranscriptionProvider(text="this is taking forever"),
        text_emotion=StubTextEmotionProvider(source_scores={"anger": 0.6, "disgust": 0.4}),
    )
    analysis = provider.analyze(clip)
    evidence = InternalEvidence(snr_db=20.0)
    updated = provider.attach_to_evidence(evidence, analysis)
    assert updated.transcript_text == "this is taking forever"
    assert "linguistic_frustrated" in updated.component_scores or "linguistic_upset" in updated.component_scores
    assert "transcription_latency_ms" in updated.component_scores
    # InternalEvidence still has no final emotional_tone field — fusion not applied.
    assert not hasattr(updated, "emotional_tone")


def test_empty_source_scores_default_to_neutral() -> None:
    empty = map_source_scores({})
    assert empty.probabilities[EmotionalTone.NEUTRAL.value] == pytest.approx(1.0)


def test_build_transcription_provider_stub_when_disabled() -> None:
    from app.inference.linguistic.transcription import TranscriptionConfig, build_transcription_provider

    provider = build_transcription_provider(TranscriptionConfig(enabled=False, engine="faster_whisper"))
    assert provider.name == "stub_transcription"
