"""Metamorphic robustness tests — no trial-file expected labels."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config.settings import Settings
from app.domain.schema import (
    AudioQuality,
    BackgroundNoiseSeverity,
    EmotionalIntensity,
    EmotionalTone,
    PredictionResult,
)
from app.evaluation.robustness.battery import run_robustness_battery, write_robustness_artifacts
from app.evaluation.robustness.rules import (
    INVARIANCE_RULES,
    check_codec_does_not_invent_noise,
    check_dead_air_silence_not_distress,
    check_volume_does_not_invent_escalation,
)
from app.evaluation.robustness.transforms import (
    add_noise_bed,
    compression_artifacts,
    encode_with_codec,
    insert_dead_air,
    mild_clip,
    resample,
    scale_volume,
    speech_like_base,
    telephone_band_limit,
    telephony_base,
    write_audio,
)
from app.inference.baseline_v1.provider import BaselineV1Provider


def _pred(**kwargs) -> PredictionResult:
    defaults = dict(
        emotional_tone=EmotionalTone.NEUTRAL,
        emotional_intensity=EmotionalIntensity.LOW,
        background_noise_present=False,
        background_noise_type="",
        background_noise_severity=BackgroundNoiseSeverity.NONE,
        audio_quality=AudioQuality.CLEAR,
        speaker_overlap_present=False,
        long_silence_present=False,
        confidence=0.5,
    )
    defaults.update(kwargs)
    return PredictionResult(**defaults)


def test_transforms_produce_finite_audio(tmp_path: Path) -> None:
    base = telephony_base(2.0)
    variants = [
        scale_volume(base, 0.3),
        scale_volume(base, 1.7),
        mild_clip(base),
        telephone_band_limit(base),
        resample(base, 8000),
        resample(base, 44100),
        add_noise_bed(base, kind="office"),
        add_noise_bed(base, kind="tv"),
        add_noise_bed(base, kind="road"),
        add_noise_bed(base, kind="wind"),
        add_noise_bed(base, kind="static"),
        insert_dead_air(base, 3.0),
    ]
    for i, wave in enumerate(variants):
        assert wave.samples.size > 0
        assert float(abs(wave.mono()).max()) <= 1.0001
        write_audio(tmp_path / f"v{i}.wav", wave)


def test_codec_roundtrips(tmp_path: Path) -> None:
    base = speech_like_base(1.5)
    for codec in ("wav", "mp3", "ogg"):
        path = encode_with_codec(base, tmp_path / f"x.{codec}", codec=codec)
        assert path.exists() and path.stat().st_size > 0


def test_compression_artifacts_transform(tmp_path: Path) -> None:
    wave = compression_artifacts(telephony_base(1.5), bitrate_k=32)
    path = write_audio(tmp_path / "c.wav", wave)
    assert path.exists()


def test_rule_volume_neutral_to_upset_fails() -> None:
    base = _pred(emotional_tone=EmotionalTone.NEUTRAL)
    bad = _pred(emotional_tone=EmotionalTone.UPSET)
    fails = check_volume_does_not_invent_escalation(bad, base, {})
    assert fails
    ok = check_volume_does_not_invent_escalation(
        _pred(emotional_tone=EmotionalTone.NEUTRAL), base, {}
    )
    assert not ok


def test_rule_codec_noise_invention() -> None:
    base = _pred(background_noise_present=False)
    bad = _pred(background_noise_present=True, background_noise_type="hiss", background_noise_severity=BackgroundNoiseSeverity.LOW)
    assert check_codec_does_not_invent_noise(bad, base, {})
    assert not check_codec_does_not_invent_noise(base, base, {})


def test_rule_dead_air() -> None:
    good = _pred(long_silence_present=True, emotional_tone=EmotionalTone.NEUTRAL)
    assert not check_dead_air_silence_not_distress(good, None, {})
    bad_silence = _pred(long_silence_present=False)
    assert "dead_air_did_not_set_long_silence" in check_dead_air_silence_not_distress(
        bad_silence, None, {}
    )
    bad_tone = _pred(long_silence_present=True, emotional_tone=EmotionalTone.DISTRESSED)
    assert "dead_air_invented_emotional_distress" in check_dead_air_silence_not_distress(
        bad_tone, None, {}
    )


def test_invariance_rule_catalog_complete() -> None:
    expected = {
        "volume_no_escalation",
        "codec_no_noise",
        "telephony_not_severe",
        "noise_fields_not_auto_distress",
        "dead_air_silence_not_distress",
        "pauses_not_long_silence",
        "resample_tone_stability",
        "channel_no_noise",
        "dropouts_no_distress",
        "overlap_detected",
        "mild_clip_no_noise",
        "compression_no_distress",
        "boundary_burst_no_distress",
    }
    assert set(INVARIANCE_RULES) == expected


def test_battery_runs_without_trial_labels(tmp_path: Path) -> None:
    settings = Settings(
        artifacts_dir=tmp_path,
        app_env="development",
        auth_password="x",
        auth_password_hash="",
        linguistic_enabled=False,
        acoustic_ser_enabled=False,
    )
    out = tmp_path / "robustness"
    report = run_robustness_battery(
        out_dir=out,
        settings=settings,
        provider=BaselineV1Provider(settings=settings),
    )
    paths = write_robustness_artifacts(report, out)
    assert paths["results_json"].exists()
    assert paths["report_md"].exists()
    assert report.to_dict()["trial_labels_used"] is False
    assert report.n_cases >= 20
    # Hard invariances: volume/codec/telephony/silence/resample must not break.
    hard_rule_ids = {
        "volume_no_escalation",
        "codec_no_noise",
        "telephony_not_severe",
        "dead_air_silence_not_distress",
        "pauses_not_long_silence",
        "resample_tone_stability",
        "channel_no_noise",
        "dropouts_no_distress",
        "mild_clip_no_noise",
        "compression_no_distress",
        "boundary_burst_no_distress",
    }
    for case in report.cases:
        if case.error:
            pytest.fail(f"{case.case_id} errored: {case.error}")
        if any(rid in hard_rule_ids for rid in case.rule_ids) and case.rule_failures:
            # Soft detectors intentionally excluded from hard set above.
            pytest.fail(f"{case.case_id} failed hard invariance: {case.rule_failures}")
