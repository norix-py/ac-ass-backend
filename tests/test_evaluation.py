"""Tests for evaluation / experimentation framework."""

from __future__ import annotations

import csv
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
from app.evaluation.artifacts import write_evaluation_artifacts
from app.evaluation.dataset import load_labeled_batch
from app.evaluation.experiments import (
    EXPERIMENT_PROVIDER_IDS,
    calibration_for_experiment,
)
from app.evaluation.grouping import infer_group_id, leave_one_group_out
from app.evaluation.metrics import (
    evaluate_multifield,
    evaluate_noise_type,
    evaluate_tone_predictions,
)
from app.evaluation.runner import compare_experiments, run_evaluation, summarize_logo_folds
from app.inference.fusion import CalibrationConfig
from audio_fixtures import sine_wave, speech_like_bursts, white_noise, write_wav


def _pred(
    *,
    tone: EmotionalTone = EmotionalTone.NEUTRAL,
    intensity: EmotionalIntensity = EmotionalIntensity.LOW,
    noise: bool = False,
    noise_type: str = "",
    severity: BackgroundNoiseSeverity = BackgroundNoiseSeverity.NONE,
    quality: AudioQuality = AudioQuality.CLEAR,
    overlap: bool = False,
    silence: bool = False,
    confidence: float = 0.5,
) -> PredictionResult:
    if noise and severity is BackgroundNoiseSeverity.NONE:
        severity = BackgroundNoiseSeverity.LOW
    if noise and not noise_type:
        noise_type = "office chatter"
    if not noise:
        noise_type = ""
        severity = BackgroundNoiseSeverity.NONE
    return PredictionResult(
        emotional_tone=tone,
        emotional_intensity=intensity,
        background_noise_present=noise,
        background_noise_type=noise_type,
        background_noise_severity=severity,
        audio_quality=quality,
        speaker_overlap_present=overlap,
        long_silence_present=silence,
        confidence=confidence,
    )


def _write_labeled_batch(tmp_path: Path, n: int = 3) -> Path:
    """Create a tiny labeled batch with two groups for LOGO."""
    batch = tmp_path / "batch"
    batch.mkdir()
    tones = [
        EmotionalTone.SATISFIED,
        EmotionalTone.FRUSTRATED,
        EmotionalTone.NEUTRAL,
    ]
    waves = [speech_like_bursts(1.0), white_noise(1.0), sine_wave(1.0)]
    names = ["call_a_part1.wav", "call_a_part2.wav", "call_b_01.wav"]
    # Explicit groups: segmented call_a clips share a group; call_b is separate.
    group_ids = ["call_a", "call_a", "call_b"]
    rows = []
    for i in range(min(n, 3)):
        write_wav(batch / names[i], waves[i], 16000)
        label = _pred(
            tone=tones[i],
            noise=(i == 1),
            noise_type="road noise" if i == 1 else "",
            severity=BackgroundNoiseSeverity.MEDIUM if i == 1 else BackgroundNoiseSeverity.NONE,
            quality=AudioQuality.CLEAR,
            confidence=0.6,
        )
        rows.append(
            {
                "name": names[i],
                "result_json": json.dumps(label.to_contract_dict()),
                "group_id": group_ids[i],
            }
        )
    with (batch / "labels.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["name", "result_json", "group_id"])
        writer.writeheader()
        writer.writerows(rows)
    return batch


def test_infer_group_id_preserves_independent_call_stems() -> None:
    """call_001 / call_002 / call_003 must remain three distinct groups by default."""
    assert infer_group_id("call_001.ogg") == "call_001"
    assert infer_group_id("call_002.ogg") == "call_002"
    assert infer_group_id("call_003.ogg") == "call_003"
    groups = {
        infer_group_id("call_001.ogg"),
        infer_group_id("call_002.ogg"),
        infer_group_id("call_003.ogg"),
    }
    assert groups == {"call_001", "call_002", "call_003"}
    assert len(leave_one_group_out(sorted(groups))) == 3


def test_infer_group_id_does_not_strip_numeric_or_part_suffixes() -> None:
    # No silent merge from shared prefixes — full stems stay distinct.
    assert infer_group_id("call_001_part1.wav") == "call_001_part1"
    assert infer_group_id("call_001_part2.wav") == "call_001_part2"
    assert infer_group_id("call_001_part1.wav") != infer_group_id("call_001_part2.wav")
    assert infer_group_id("speaker_x_01.wav") != infer_group_id("speaker_x_02.wav")
    assert infer_group_id("unique_only.wav") == "unique_only"


def test_infer_group_id_prefers_explicit_manifest_group() -> None:
    assert infer_group_id("call_001_part1.wav", explicit="call_001") == "call_001"
    assert infer_group_id("call_001_part2.wav", explicit="call_001") == "call_001"
    assert infer_group_id("x.wav", explicit="group_z") == "group_z"
    # Segmented files group together only via explicit shared id.
    assert infer_group_id("seg_a.wav", explicit="session_9") == infer_group_id(
        "seg_b.wav", explicit="session_9"
    )


def test_leave_one_group_out_holds_groups_out() -> None:
    groups = ["a", "a", "b", "c"]
    folds = leave_one_group_out(groups)
    assert len(folds) == 3
    for fold in folds:
        held = {groups[i] for i in fold.test_indices}
        train = {groups[i] for i in fold.train_indices}
        assert held == {fold.held_out_group}
        assert fold.held_out_group not in train
        assert fold.is_validation_fold is True


def test_multifield_metrics_and_small_n_caveat() -> None:
    expected = [
        _pred(tone=EmotionalTone.SATISFIED, noise=True, noise_type="office chatter"),
        _pred(tone=EmotionalTone.FRUSTRATED, quality=AudioQuality.SLIGHTLY_IMPAIRED),
        _pred(tone=EmotionalTone.NEUTRAL, silence=True),
    ]
    predicted = [
        _pred(tone=EmotionalTone.SATISFIED, noise=True, noise_type="Office Chatter"),
        _pred(tone=EmotionalTone.NEUTRAL, quality=AudioQuality.SLIGHTLY_IMPAIRED),
        _pred(tone=EmotionalTone.NEUTRAL, silence=True, confidence=0.4),
    ]
    multi = evaluate_multifield(
        expected,
        predicted,
        split="full_set_calibration_check",
        is_validation=False,
        n_groups=2,
    )
    assert multi.small_n is True
    assert multi.is_training_set_report is False
    assert "hidden-set" in multi.disclaimer.lower() or "calibration" in multi.disclaimer.lower()
    assert abs(multi.emotional_tone.accuracy - (2 / 3)) < 1e-9
    assert 0.0 <= multi.emotional_tone.macro_f1 <= 1.0
    assert multi.emotional_intensity.n_examples == 3
    assert multi.background_noise_present.n_examples == 3
    assert multi.audio_quality.accuracy == 1.0
    assert multi.long_silence_present.accuracy == 1.0
    assert multi.background_noise_type.n_both_present == 1
    assert multi.background_noise_type.normalized_match_rate == 1.0
    assert "open text" in multi.background_noise_type.caveat.lower()


def test_noise_type_not_forced_as_semantic_accuracy() -> None:
    expected = [_pred(noise=True, noise_type="keyboard typing")]
    predicted = [_pred(noise=True, noise_type="typing on keyboard")]
    metrics = evaluate_noise_type(expected, predicted)
    assert metrics.exact_match_rate == 0.0
    assert metrics.mean_token_jaccard is not None
    assert metrics.mean_token_jaccard < 1.0
    assert "semantically meaningful" in metrics.caveat


def test_training_set_report_flag_is_explicit() -> None:
    expected = [_pred(tone=EmotionalTone.NEUTRAL)]
    predicted = [_pred(tone=EmotionalTone.NEUTRAL)]
    multi = evaluate_multifield(
        expected,
        predicted,
        split="fit_on_all",
        is_training_set_report=True,
        is_validation=False,
    )
    assert multi.is_training_set_report is True
    assert "TRAINING-SET" in multi.disclaimer


def test_artifacts_written(tmp_path: Path) -> None:
    examples_batch = _write_labeled_batch(tmp_path)
    batch = load_labeled_batch(examples_batch, settings=Settings(artifacts_dir=tmp_path))
    assert batch.n_labeled == 3
    assert batch.n_groups == 2

    predicted = [ex.expected for ex in batch.examples]
    evaluation = evaluate_multifield(
        [ex.expected for ex in batch.examples],
        predicted,
        split="full_set_calibration_check",
        n_groups=batch.n_groups,
    )
    out = tmp_path / "evaluation"
    paths = write_evaluation_artifacts(
        out,
        provider_name="test",
        examples=batch.examples,
        predicted=predicted,
        evaluation=evaluation,
        logo_summary={"n_folds": 2, "mean_tone_macro_f1": 1.0},
    )
    assert paths["metrics_json"].is_file()
    assert paths["predictions_csv"].is_file()
    assert paths["confusion_matrix_csv"].is_file()
    assert paths["confusion_matrix_json"].is_file()
    assert paths["report_md"].is_file()
    report = paths["report_md"].read_text(encoding="utf-8")
    assert "Emotional tone" in report
    assert "Background noise type" in report


def test_run_evaluation_end_to_end(tmp_path: Path) -> None:
    batch_dir = _write_labeled_batch(tmp_path)
    settings = Settings(artifacts_dir=tmp_path / "artifacts", analysis_sample_rate=16000)
    settings.ensure_runtime_dirs()
    result = run_evaluation(
        batch_dir,
        settings=settings,
        out_dir=settings.artifacts_dir / "evaluation",
        run_logo=True,
    )
    assert result.batch.n_labeled == 3
    assert result.full_set.is_validation is False
    assert result.logo_summary is not None
    assert result.logo_summary["n_folds"] == 2
    assert (settings.artifacts_dir / "evaluation" / "metrics.json").is_file()
    assert (settings.artifacts_dir / "evaluation" / "predictions.csv").is_file()
    assert (settings.artifacts_dir / "evaluation" / "report.md").is_file()
    payload = json.loads((settings.artifacts_dir / "evaluation" / "metrics.json").read_text())
    assert "full_set_calibration_check" in payload
    assert "leave_one_group_out_validation" in payload
    assert any("validation" in w.lower() or "full_set" in w.lower() for w in payload["warnings"])


def test_compare_experiments_refuses_full_set_winner_without_logo(tmp_path: Path) -> None:
    batch = tmp_path / "batch"
    batch.mkdir()
    write_wav(batch / "only.wav", sine_wave(0.8), 16000)
    label = _pred(tone=EmotionalTone.NEUTRAL)
    with (batch / "labels.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["name", "result_json"])
        writer.writerow(["only.wav", json.dumps(label.to_contract_dict())])
    settings = Settings(artifacts_dir=tmp_path / "artifacts", analysis_sample_rate=16000)
    settings.ensure_runtime_dirs()

    comparison = compare_experiments(
        batch,
        experiment_ids=("baseline_v1", "hybrid_ensemble"),
        settings=settings,
        out_dir=settings.artifacts_dir / "experiments" / "cmp",
    )
    assert comparison["selection"]["winner"] is None
    note = comparison["selection"]["note"].lower()
    assert "full-set" in note or "leave-one-group-out" in note or "groups" in note


def test_compare_experiments_uses_logo_when_available(tmp_path: Path) -> None:
    from app.inference.orchestrator import build_baseline_v1_provider

    batch_dir = _write_labeled_batch(tmp_path)
    settings = Settings(artifacts_dir=tmp_path / "artifacts", analysis_sample_rate=16000)
    settings.ensure_runtime_dirs()

    # Factory injects analyzers so LOGO winner logic can be tested without ML deps.
    def factory(_exp_id: str):
        return build_baseline_v1_provider(settings)

    comparison = compare_experiments(
        batch_dir,
        experiment_ids=("baseline_v1", "hybrid_ensemble"),
        settings=settings,
        out_dir=settings.artifacts_dir / "experiments" / "cmp2",
        provider_factory=factory,
    )
    assert comparison["selection"]["winner"] in {"baseline_v1", "hybrid_ensemble"}
    assert comparison["selection"]["criterion"] == "leave_one_group_out_mean_tone_macro_f1"
    assert (settings.artifacts_dir / "experiments" / "cmp2" / "comparison.json").is_file()


def test_compare_experiments_marks_hybrid_unavailable_without_ml(tmp_path: Path) -> None:
    batch_dir = _write_labeled_batch(tmp_path)
    settings = Settings(artifacts_dir=tmp_path / "artifacts", analysis_sample_rate=16000)
    settings.ensure_runtime_dirs()
    comparison = compare_experiments(
        batch_dir,
        experiment_ids=("baseline_v1", "hybrid_ensemble"),
        settings=settings,
        out_dir=settings.artifacts_dir / "experiments" / "cmp3",
    )
    assert comparison["experiments"]["baseline_v1"]["status"] == "evaluated"
    assert comparison["experiments"]["hybrid_ensemble"]["status"] == "unavailable"
    assert comparison["selection"]["winner"] == "baseline_v1"


def test_experiment_calibrations_differ() -> None:
    base = CalibrationConfig()
    weights = {
        eid: calibration_for_experiment(eid, base).weights.as_dict()
        for eid in EXPERIMENT_PROVIDER_IDS
    }
    assert weights["semantic_only"]["linguistic"] > weights["baseline_v1"]["linguistic"]
    assert weights["acoustic_emotion_only"]["acoustic_ser"] > weights["hybrid_ensemble"]["prosody"]
    assert abs(sum(weights["hybrid_ensemble"].values()) - 1.0) < 1e-6


def test_summarize_logo_never_includes_train_fit() -> None:
    expected = [_pred(tone=EmotionalTone.NEUTRAL), _pred(tone=EmotionalTone.SATISFIED)]
    predicted = [_pred(tone=EmotionalTone.NEUTRAL), _pred(tone=EmotionalTone.NEUTRAL)]
    fold = evaluate_multifield(
        expected,
        predicted,
        split="logo_holdout_a",
        is_validation=True,
    )
    summary = summarize_logo_folds([fold])
    assert summary is not None
    assert "never" in summary["note"].lower()
    assert summary["mean_tone_macro_f1"] == fold.emotional_tone.macro_f1


def test_legacy_evaluate_tone_predictions_still_works() -> None:
    expected = [_pred(tone=EmotionalTone.FRUSTRATED)]
    predicted = [_pred(tone=EmotionalTone.FRUSTRATED, confidence=0.7)]
    summary = evaluate_tone_predictions(expected, predicted)
    assert summary.accuracy == 1.0
    assert summary.n_examples == 1
