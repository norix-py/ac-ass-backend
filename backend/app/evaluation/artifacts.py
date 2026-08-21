"""Write evaluation artifacts under artifacts/evaluation/."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.domain.schema import PredictionResult
from app.evaluation.dataset import LabeledExample
from app.evaluation.metrics import ClassificationMetrics, MultiFieldEvaluation


def write_metrics_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")


def write_predictions_csv(
    path: Path,
    *,
    examples: Sequence[LabeledExample],
    predicted: list[PredictionResult],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "group_id",
        "filename",
        "expected_emotional_tone",
        "predicted_emotional_tone",
        "expected_emotional_intensity",
        "predicted_emotional_intensity",
        "expected_background_noise_present",
        "predicted_background_noise_present",
        "expected_background_noise_severity",
        "predicted_background_noise_severity",
        "expected_background_noise_type",
        "predicted_background_noise_type",
        "expected_audio_quality",
        "predicted_audio_quality",
        "expected_speaker_overlap_present",
        "predicted_speaker_overlap_present",
        "expected_long_silence_present",
        "predicted_long_silence_present",
        "predicted_confidence",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for ex, pred in zip(examples, predicted, strict=True):
            exp = ex.expected
            writer.writerow(
                {
                    "sample_id": ex.sample_id,
                    "group_id": ex.group_id,
                    "filename": ex.filename,
                    "expected_emotional_tone": exp.emotional_tone.value,
                    "predicted_emotional_tone": pred.emotional_tone.value,
                    "expected_emotional_intensity": exp.emotional_intensity.value,
                    "predicted_emotional_intensity": pred.emotional_intensity.value,
                    "expected_background_noise_present": exp.background_noise_present,
                    "predicted_background_noise_present": pred.background_noise_present,
                    "expected_background_noise_severity": exp.background_noise_severity.value,
                    "predicted_background_noise_severity": pred.background_noise_severity.value,
                    "expected_background_noise_type": exp.background_noise_type,
                    "predicted_background_noise_type": pred.background_noise_type,
                    "expected_audio_quality": exp.audio_quality.value,
                    "predicted_audio_quality": pred.audio_quality.value,
                    "expected_speaker_overlap_present": exp.speaker_overlap_present,
                    "predicted_speaker_overlap_present": pred.speaker_overlap_present,
                    "expected_long_silence_present": exp.long_silence_present,
                    "predicted_long_silence_present": pred.long_silence_present,
                    "predicted_confidence": f"{pred.confidence:.6f}",
                }
            )


def write_confusion_matrix_csv(path: Path, metrics: ClassificationMetrics) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["true_label", "pred_label", "count"])
        for true_label in metrics.labels:
            for pred_label in metrics.labels:
                writer.writerow(
                    [true_label, pred_label, metrics.confusion[true_label][pred_label]]
                )


def write_confusion_matrix_json(path: Path, metrics: ClassificationMetrics) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"field": metrics.field, "labels": list(metrics.labels), "matrix": metrics.confusion},
            indent=2,
        ),
        encoding="utf-8",
    )


def write_report_md(
    path: Path,
    *,
    title: str,
    provider_name: str,
    evaluation: MultiFieldEvaluation,
    logo_summary: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tone = evaluation.emotional_tone
    lines = [
        f"# {title}",
        "",
        f"**Provider:** `{provider_name}`  ",
        f"**Split:** `{evaluation.split}`  ",
        f"**Examples:** {evaluation.n_examples}  ",
        f"**Groups:** {evaluation.n_groups}  ",
        f"**Validation report:** {evaluation.is_validation}  ",
        f"**Training-set report:** {evaluation.is_training_set_report}  ",
        "",
        "## Disclaimer",
        "",
        evaluation.disclaimer,
        "",
        "## Emotional tone (primary)",
        "",
        f"- Accuracy: **{tone.accuracy:.4f}**",
        f"- Macro precision: **{tone.macro_precision:.4f}**",
        f"- Macro recall: **{tone.macro_recall:.4f}**",
        f"- Macro F1: **{tone.macro_f1:.4f}**",
        "",
        "### Per-class F1",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for lab in tone.labels:
        lines.append(
            f"| {lab} | {tone.per_class_precision[lab]:.4f} | "
            f"{tone.per_class_recall[lab]:.4f} | {tone.per_class_f1[lab]:.4f} | "
            f"{tone.support[lab]} |"
        )
    lines.extend(["", "### Other fields", ""])
    for metrics in (
        evaluation.emotional_intensity,
        evaluation.background_noise_present,
        evaluation.background_noise_severity,
        evaluation.audio_quality,
        evaluation.speaker_overlap_present,
        evaluation.long_silence_present,
    ):
        lines.append(
            f"- **{metrics.field}**: accuracy={metrics.accuracy:.4f}, "
            f"macro_f1={metrics.macro_f1:.4f}"
        )

    nt = evaluation.background_noise_type
    lines.extend(
        [
            "",
            "## Background noise type (open text)",
            "",
            nt.caveat,
            "",
            f"- Pairs both present: {nt.n_both_present}",
            f"- Exact match rate: {nt.exact_match_rate}",
            f"- Normalized match rate: {nt.normalized_match_rate}",
            f"- Mean token Jaccard: {nt.mean_token_jaccard}",
            "",
            "## Confidence",
            "",
            f"- Mean confidence: {evaluation.mean_confidence:.4f}",
            f"- When tone correct: {evaluation.confidence_when_tone_correct:.4f}",
            f"- When tone incorrect: {evaluation.confidence_when_tone_incorrect:.4f}",
        ]
    )
    if logo_summary:
        lines.extend(
            [
                "",
                "## Leave-one-group-out (validation)",
                "",
                "Held-out fold metrics only — never average training-fold fit scores.",
                "",
                "```json",
                json.dumps(logo_summary, indent=2),
                "```",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_evaluation_artifacts(
    out_dir: Path,
    *,
    provider_name: str,
    examples: Sequence[LabeledExample],
    predicted: list[PredictionResult],
    evaluation: MultiFieldEvaluation,
    logo_summary: dict[str, Any] | None = None,
    metrics_payload: dict[str, Any] | None = None,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    metrics_path = out_dir / "metrics.json"
    payload = metrics_payload or {
        "provider": provider_name,
        "evaluation": evaluation.to_dict(),
        "leave_one_group_out": logo_summary,
    }
    write_metrics_json(metrics_path, payload)
    paths["metrics_json"] = metrics_path

    pred_path = out_dir / "predictions.csv"
    write_predictions_csv(pred_path, examples=examples, predicted=predicted)
    paths["predictions_csv"] = pred_path

    cm_csv = out_dir / "confusion_matrix.csv"
    write_confusion_matrix_csv(cm_csv, evaluation.emotional_tone)
    paths["confusion_matrix_csv"] = cm_csv

    cm_json = out_dir / "confusion_matrix.json"
    write_confusion_matrix_json(cm_json, evaluation.emotional_tone)
    paths["confusion_matrix_json"] = cm_json

    report = out_dir / "report.md"
    write_report_md(
        report,
        title="Evaluation Report",
        provider_name=provider_name,
        evaluation=evaluation,
        logo_summary=logo_summary,
    )
    paths["report_md"] = report
    return paths
