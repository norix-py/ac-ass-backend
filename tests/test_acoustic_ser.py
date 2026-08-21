"""Unit tests for acoustic SER mapping, aggregation, and fallback (no model download)."""

from pathlib import Path

import pytest

from app.audio.ingest import load_audio_clip
from app.audio.models import AudioSegment
from app.config.settings import Settings
from app.domain.schema import EmotionalTone
from app.inference.acoustic_ser.aggregation import AggregationConfig, aggregate_segments, escalation_mass
from app.inference.acoustic_ser.engine import ScriptedAcousticSerEngine, StubAcousticSerEngine
from app.inference.acoustic_ser.mapping import map_native_scores
from app.inference.acoustic_ser.models import AcousticSegmentEmotion
from app.inference.acoustic_ser.provider import AcousticSerProvider
from app.inference.evidence import InternalEvidence
from audio_fixtures import speech_like_bursts, write_wav


def _seg(
    index: int,
    start: float,
    end: float,
    probs: dict[str, float],
    *,
    uncertainty: float = 0.1,
) -> AcousticSegmentEmotion:
    score = max(probs.values())
    return AcousticSegmentEmotion(
        segment_index=index,
        start_seconds=start,
        end_seconds=end,
        probabilities=probs,
        score=score,
        uncertainty=uncertainty,
        native_top_label=None,
    )


def test_map_hap_tilts_satisfied_not_native_label() -> None:
    probs, unc, top = map_native_scores({"hap": 0.8, "neu": 0.2})
    assert set(probs) == {t.value for t in EmotionalTone}
    assert "hap" not in probs
    assert probs[EmotionalTone.SATISFIED.value] > probs[EmotionalTone.DISTRESSED.value]
    assert top == "hap"
    assert 0.0 <= unc <= 1.0


def test_map_ang_splits_upset_and_frustrated_with_uncertainty() -> None:
    probs, unc, _ = map_native_scores({"ang": 1.0})
    assert probs[EmotionalTone.UPSET.value] > 0.0
    assert probs[EmotionalTone.FRUSTRATED.value] > 0.0
    assert unc >= 0.3  # anger mapping is intentionally uncertain


def test_map_sad_is_uncertain_not_forced_distressed() -> None:
    probs, unc, _ = map_native_scores({"sad": 1.0})
    assert probs[EmotionalTone.DISTRESSED.value] < 0.7
    assert probs[EmotionalTone.NEUTRAL.value] > 0.2
    assert unc >= 0.4


def test_map_unknown_label_goes_neutral_with_high_uncertainty() -> None:
    probs, unc, _ = map_native_scores({"mysterious_emotion": 1.0})
    assert probs[EmotionalTone.NEUTRAL.value] == pytest.approx(1.0)
    assert unc >= 0.7


def test_short_escalation_not_erased_by_long_neutral() -> None:
    segments = [
        _seg(
            0,
            0.0,
            20.0,
            {
                "neutral": 0.85,
                "satisfied": 0.05,
                "frustrated": 0.05,
                "upset": 0.03,
                "distressed": 0.02,
            },
        ),
        _seg(
            1,
            20.0,
            22.0,
            {
                "neutral": 0.05,
                "satisfied": 0.02,
                "frustrated": 0.15,
                "upset": 0.55,
                "distressed": 0.23,
            },
            uncertainty=0.2,
        ),
    ]
    agg, conf, unc, weighted = aggregate_segments(
        segments,
        config=AggregationConfig(
            duration_power=0.7,
            escalation_boost=2.5,
            escalation_threshold=0.35,
            max_segment_weight_fraction=0.45,
        ),
    )
    # Pure duration weighting would bury 2s in 20s; escalation boost must keep upset mass visible.
    assert agg[EmotionalTone.UPSET.value] > 0.12
    assert weighted[1].weight is not None
    assert weighted[1].weight > (2.0 / 22.0)  # more than raw duration share
    assert conf > 0.0


def test_single_noisy_frame_cannot_dominate() -> None:
    segments = [
        _seg(
            0,
            0.0,
            10.0,
            {
                "neutral": 0.7,
                "satisfied": 0.1,
                "frustrated": 0.1,
                "upset": 0.05,
                "distressed": 0.05,
            },
        ),
        _seg(
            1,
            10.0,
            10.05,
            {
                "neutral": 0.01,
                "satisfied": 0.01,
                "frustrated": 0.05,
                "upset": 0.05,
                "distressed": 0.88,
            },
            uncertainty=0.8,
        ),
    ]
    agg, _, _, weighted = aggregate_segments(
        segments,
        config=AggregationConfig(max_segment_weight_fraction=0.45, min_segment_seconds=0.25),
    )
    assert weighted[1].weight is not None
    assert weighted[1].weight <= 0.45 + 1e-6
    # Distressed must not become near-certain from a 50ms blip.
    assert agg[EmotionalTone.DISTRESSED.value] < 0.55


def test_provider_segment_and_aggregate_with_scripted_engine(tmp_path: Path) -> None:
    # Long clip so segmentation produces multiple windows
    path = write_wav(tmp_path / "long.wav", speech_like_bursts(8.0), 16000)
    clip = load_audio_clip(
        path,
        settings=Settings(artifacts_dir=tmp_path, analysis_sample_rate=16000),
    )
    from app.audio.segment import SegmentConfig

    provider = AcousticSerProvider(
        engine=ScriptedAcousticSerEngine(
            {
                0: {"neu": 0.9, "hap": 0.1},
                1: {"ang": 0.85, "neu": 0.15},
                2: {"neu": 0.8, "sad": 0.2},
            }
        ),
        segment_config=SegmentConfig(
            enabled=True,
            max_duration_seconds=3.0,
            hop_seconds=2.5,
            min_duration_seconds=0.5,
            boundary_guard_seconds=0.1,
        ),
    )
    result = provider.analyze(clip)
    assert result.fallback is False
    assert len(result.segments) >= 2
    for seg in result.segments:
        assert set(seg.probabilities) == {t.value for t in EmotionalTone}
        assert seg.start_seconds <= seg.end_seconds
        assert "ang" not in seg.probabilities
    assert set(result.aggregated_probabilities) == {t.value for t in EmotionalTone}
    assert result.aggregated_prediction in {t.value for t in EmotionalTone}
    assert 0.0 <= result.provider_confidence <= 1.0
    assert result.latency_ms >= 0.0


def test_attach_strips_native_labels_from_evidence(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "a.wav", speech_like_bursts(1.0), 16000)
    clip = load_audio_clip(path, settings=Settings(artifacts_dir=tmp_path))
    provider = AcousticSerProvider(engine=StubAcousticSerEngine({"ang": 0.7, "neu": 0.3}))
    result = provider.analyze(clip)
    assert result.segments[0].native_top_label == "ang"
    evidence = provider.attach_to_evidence(InternalEvidence(), result)
    assert "acoustic_ser_upset" in evidence.component_scores or "acoustic_ser_frustrated" in evidence.component_scores
    for seg in evidence.acoustic_ser["segments"]:
        assert "native_top_label" not in seg
    assert "ang" not in evidence.acoustic_ser["aggregated_probabilities"]


def test_graceful_fallback_when_engine_raises(tmp_path: Path) -> None:
    class BoomEngine:
        name = "boom"

        def predict_native(self, segment: AudioSegment) -> dict[str, float]:
            raise RuntimeError("model weights missing")

    path = write_wav(tmp_path / "a.wav", speech_like_bursts(1.0), 16000)
    clip = load_audio_clip(path, settings=Settings(artifacts_dir=tmp_path))
    provider = AcousticSerProvider(engine=BoomEngine())  # type: ignore[arg-type]
    result = provider.analyze(clip)
    assert result.fallback is True
    assert result.fallback_reason is not None
    assert result.aggregated_prediction == EmotionalTone.NEUTRAL.value
    assert result.provider_confidence <= 0.2
    assert result.aggregated_probabilities[EmotionalTone.NEUTRAL.value] == pytest.approx(1.0)


def test_escalation_mass_helper() -> None:
    assert escalation_mass({"upset": 0.4, "distressed": 0.2, "frustrated": 0.2, "neutral": 0.2}) == pytest.approx(
        0.4 + 0.2 + 0.1
    )
