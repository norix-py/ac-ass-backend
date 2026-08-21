"""Tests for A/B/C/D model-selection exercise."""

from __future__ import annotations

import json
from pathlib import Path

from app.config.settings import Settings
from app.domain.schema import (
    AudioQuality,
    BackgroundNoiseSeverity,
    EmotionalIntensity,
    EmotionalTone,
    PredictionResult,
)
from app.evaluation.model_selection import (
    SELECTION_SYSTEMS,
    provisional_production_choice,
    run_model_selection,
    select_winner,
    system_by_letter,
)
from audio_fixtures import speech_like_bursts, white_noise, write_wav


def _pred(tone: EmotionalTone) -> PredictionResult:
    return PredictionResult(
        emotional_tone=tone,
        emotional_intensity=EmotionalIntensity.LOW,
        background_noise_present=False,
        background_noise_type="",
        background_noise_severity=BackgroundNoiseSeverity.NONE,
        audio_quality=AudioQuality.CLEAR,
        speaker_overlap_present=False,
        long_silence_present=False,
        confidence=0.5,
    )


def test_selection_systems_are_materially_different():
    letters = [s.letter for s in SELECTION_SYSTEMS]
    assert letters == ["A", "B", "C", "D"]
    assert system_by_letter("A").attach_linguistic is False
    assert system_by_letter("A").attach_acoustic_ser is False
    assert system_by_letter("B").attach_acoustic_ser is True
    assert system_by_letter("C").attach_linguistic is True
    assert system_by_letter("D").attach_linguistic and system_by_letter("D").attach_acoustic_ser


def test_select_winner_refuses_full_set_only():
    rows = [
        {
            "system": "A",
            "emotional_tone": {"logo_mean_macro_f1": None, "macro_f1": 1.0},
        },
        {
            "system": "D",
            "emotional_tone": {"logo_mean_macro_f1": None, "macro_f1": 0.9},
        },
    ]
    selection = select_winner(rows)
    assert selection["accuracy_winner"] is None


def test_provisional_production_is_a_without_logo():
    choice = provisional_production_choice(
        accuracy_selection={"accuracy_winner": None},
        labeled_available=False,
        system_rows=[],
    )
    assert choice["selected_system"] == "A"
    assert choice["linguistic_enabled"] is False
    assert choice["provisional"] is True


def test_provisional_prefers_d_when_meaningfully_better():
    def _row(letter, tone_acc, inten_acc, cost=0.001, under=True):
        return {
            "system": letter,
            "status": "evaluated",
            "measured_on_labeled_batch": True,
            "emotional_tone": {"accuracy": tone_acc, "macro_f1": tone_acc * 0.8},
            "other_fields": {"emotional_intensity": {"accuracy": inten_acc}},
            "runtime_cost": {
                "measured": True,
                "under_cost_ceiling": under,
                "estimated_cost_per_audio_minute_usd": cost,
                "mean_runtime_ms": 1000.0,
            },
        }

    choice = provisional_production_choice(
        accuracy_selection={"accuracy_winner": "B"},
        labeled_available=True,
        system_rows=[
            _row("A", 0.33, 0.67, cost=0.0002),
            _row("B", 0.67, 0.33, cost=0.0009),
            _row("C", 0.33, 0.67, cost=0.0004),
            _row("D", 0.67, 0.67, cost=0.0010),
        ],
        robustness_status={"hard_invariances_passed": True, "available": True},
    )
    assert choice["selected_system"] == "D"
    assert choice["linguistic_enabled"] is True
    assert choice["acoustic_ser_enabled"] is True
    assert choice["measurement_label"] == "MEASURED ON THREE PROVIDED CALLS"


def test_model_selection_without_labels_does_not_fabricate(tmp_path: Path):
    settings = Settings(
        artifacts_dir=tmp_path,
        app_env="test",
        auth_password="changeme",
        auth_password_hash="",
    )
    report = run_model_selection(None, settings=settings, out_dir=tmp_path / "ms")
    assert report["labeled_available"] is False
    assert report["uncertainty"]["fabricated_metrics"] is False
    assert report["production_selection"]["selected_system"] == "A"
    assert all(row.get("emotional_tone") is None for row in report["results"])
    assert (tmp_path / "ms" / "model_selection.json").is_file()


def test_model_selection_on_tiny_labeled_batch(tmp_path: Path):
    batch = tmp_path / "labeled"
    batch.mkdir()
    write_wav(batch / "call_a.wav", speech_like_bursts(1.0), 16000)
    write_wav(batch / "call_b.wav", white_noise(1.0), 16000)
    import csv

    rows = [
        {
            "name": "call_a.wav",
            "result_json": _pred(EmotionalTone.NEUTRAL).model_dump_json(),
            "group_id": "g1",
        },
        {
            "name": "call_b.wav",
            "result_json": _pred(EmotionalTone.FRUSTRATED).model_dump_json(),
            "group_id": "g2",
        },
    ]
    with (batch / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", "result_json", "group_id"])
        writer.writeheader()
        writer.writerows(rows)

    settings = Settings(
        artifacts_dir=tmp_path / "artifacts",
        app_env="test",
        auth_password="changeme",
        auth_password_hash="",
        linguistic_enabled=False,
        acoustic_ser_enabled=False,
    )
    # Only System A is guaranteed without optional ML deps. B/C/D must be marked
    # unavailable rather than silently scored as baseline when models cannot load.
    report = run_model_selection(batch, settings=settings, out_dir=tmp_path / "ms2")
    assert report["labeled_available"] is True
    a_row = next(r for r in report["results"] if r["system"] == "A")
    assert a_row["status"] == "evaluated"
    assert a_row["measured_on_labeled_batch"] is True
    assert a_row["emotional_tone"]["small_n"] is True
    assert a_row["n_groups"] == 2
    assert a_row["emotional_tone"]["logo_mean_macro_f1"] is not None
    assert "runtime_cost" in a_row
    assert a_row.get("providers_requested")
    for letter in ("B", "C", "D"):
        row = next(r for r in report["results"] if r["system"] == letter)
        # Without real ML deps these must not masquerade as evaluated systems.
        assert row["status"] == "unavailable"
        assert row.get("emotional_tone") is None
        assert (tmp_path / "ms2" / f"system_{letter}_{row['experiment_id']}" / "provider_diagnostics.json").is_file()
    payload = json.loads((tmp_path / "ms2" / "model_selection.json").read_text(encoding="utf-8"))
    assert payload["uncertainty"]["fabricated_metrics"] is False
    assert payload["uncertainty"]["no_silent_provider_fallback"]
