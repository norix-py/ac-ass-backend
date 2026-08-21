"""Evaluation runner: predict labeled batch, score fields, grouped LOGO."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

from app.audio.ingest import load_audio_clip
from app.audio.models import AudioClip
from app.config.settings import Settings, get_settings
from app.domain.schema import PredictionResult
from app.evaluation.artifacts import write_evaluation_artifacts
from app.evaluation.dataset import LabeledBatch, LabeledExample, load_labeled_batch
from app.evaluation.grouping import leave_one_group_out
from app.evaluation.metrics import MultiFieldEvaluation, evaluate_multifield
from app.inference.evidence import InternalEvidence
from app.inference.orchestrator import build_baseline_v1_provider


class _Analyzer(Protocol):
    name: str

    def analyze(
        self, clip: AudioClip, *, include_evidence: bool = False
    ) -> tuple[PredictionResult, InternalEvidence | None]: ...


@dataclass(frozen=True)
class EvaluationRunResult:
    batch: LabeledBatch
    predicted: tuple[PredictionResult, ...]
    full_set: MultiFieldEvaluation
    logo_folds: tuple[MultiFieldEvaluation, ...]
    logo_summary: dict[str, Any] | None
    artifact_paths: dict[str, Path]
    provider_name: str
    runtimes_ms: tuple[float, ...] = ()
    audio_durations_s: tuple[float, ...] = ()
    failures: tuple[dict[str, str], ...] = ()


def predict_examples(
    examples: Sequence[LabeledExample],
    provider: _Analyzer,
    *,
    settings: Settings | None = None,
) -> tuple[list[PredictionResult], list[float], list[float], list[dict[str, str]]]:
    """Predict each example; capture runtime, duration, and per-file failures."""
    settings = settings or get_settings()
    predicted: list[PredictionResult] = []
    runtimes_ms: list[float] = []
    durations_s: list[float] = []
    failures: list[dict[str, str]] = []
    for ex in examples:
        started = perf_counter()
        try:
            clip = load_audio_clip(ex.path, settings=settings)
            result, _ = provider.analyze(clip, include_evidence=False)
            predicted.append(result)
            durations_s.append(float(clip.duration_seconds))
            runtimes_ms.append((perf_counter() - started) * 1000.0)
        except Exception as exc:  # noqa: BLE001 - isolate per-file failures
            failures.append(
                {
                    "filename": ex.filename,
                    "error": str(exc),
                }
            )
            # Keep alignment with labels by skipping failed clips from scoring.
            continue
    return predicted, runtimes_ms, durations_s, failures


def _subset(
    examples: Sequence[LabeledExample],
    predicted: Sequence[PredictionResult],
    indices: Sequence[int],
) -> tuple[list[LabeledExample], list[PredictionResult]]:
    exs = [examples[i] for i in indices]
    preds = [predicted[i] for i in indices]
    return exs, preds


def summarize_logo_folds(folds: Sequence[MultiFieldEvaluation]) -> dict[str, Any] | None:
    if not folds:
        return None
    tone_acc = [f.emotional_tone.accuracy for f in folds]
    tone_f1 = [f.emotional_tone.macro_f1 for f in folds]
    return {
        "n_folds": len(folds),
        "mean_tone_accuracy": float(sum(tone_acc) / len(tone_acc)),
        "mean_tone_macro_f1": float(sum(tone_f1) / len(tone_f1)),
        "fold_tone_macro_f1": [float(x) for x in tone_f1],
        "fold_ids": [f.split for f in folds],
        "note": (
            "Means are over held-out folds only. Training-fold performance is never "
            "reported as validation."
        ),
    }


def run_evaluation(
    batch_path: Path,
    *,
    provider: _Analyzer | None = None,
    settings: Settings | None = None,
    out_dir: Path | None = None,
    run_logo: bool = True,
) -> EvaluationRunResult:
    """
    Evaluate a labeled batch.

    Writes artifacts under artifacts/evaluation/ by default.
    Full-set metrics are labeled as calibration checks (not hidden-set).
    LOGO fold metrics are the validation estimates when ≥2 groups exist.
    """
    settings = settings or get_settings()
    settings.ensure_runtime_dirs()
    batch = load_labeled_batch(batch_path, settings=settings)
    if batch.n_labeled == 0:
        raise ValueError(
            "No labeled examples found. Manifest must include valid result_json labels."
        )

    provider = provider or build_baseline_v1_provider(settings)
    predicted, runtimes_ms, durations_s, failures = predict_examples(
        batch.examples, provider, settings=settings
    )
    if not predicted:
        raise ValueError(
            "All labeled examples failed during inference; see failures in evaluation output."
        )

    # Align expected labels with successfully predicted examples only.
    expected: list[PredictionResult] = []
    scored_examples: list[LabeledExample] = []
    fail_names = {f["filename"] for f in failures}
    for ex in batch.examples:
        if ex.filename in fail_names:
            continue
        scored_examples.append(ex)
        expected.append(ex.expected)
    if len(expected) != len(predicted):
        raise RuntimeError("Internal alignment error between predictions and labels.")

    full_set = evaluate_multifield(
        expected,
        predicted,
        split="full_set_calibration_check",
        is_validation=False,
        is_training_set_report=False,
        n_groups=batch.n_groups,
    )

    logo_folds: list[MultiFieldEvaluation] = []
    if run_logo and batch.n_groups >= 2:
        # Build group ids only for scored examples.
        scored_group_ids = [ex.group_id for ex in scored_examples]
        for fold in leave_one_group_out(scored_group_ids):
            _, fold_pred = _subset(scored_examples, predicted, fold.test_indices)
            fold_exp = [scored_examples[i].expected for i in fold.test_indices]
            logo_folds.append(
                evaluate_multifield(
                    fold_exp,
                    fold_pred,
                    split=fold.fold_id,
                    is_validation=True,
                    is_training_set_report=False,
                    n_groups=1,
                    disclaimer=(
                        f"Leave-one-group-out held-out group `{fold.held_out_group}` only. "
                        "Not training-set performance. Small held-out n is expected."
                    ),
                )
            )

    logo_summary = summarize_logo_folds(logo_folds)
    out = out_dir or (settings.artifacts_dir / "evaluation")
    paths = write_evaluation_artifacts(
        out,
        provider_name=getattr(provider, "name", "unknown"),
        examples=scored_examples,
        predicted=predicted,
        evaluation=full_set,
        logo_summary=logo_summary,
        metrics_payload={
            "provider": getattr(provider, "name", "unknown"),
            "batch_source": batch.source,
            "n_labeled": batch.n_labeled,
            "n_scored": len(predicted),
            "n_unlabeled": len(batch.unlabeled_filenames),
            "n_groups": batch.n_groups,
            "failures": failures,
            "runtime_ms_mean": (
                float(sum(runtimes_ms) / len(runtimes_ms)) if runtimes_ms else None
            ),
            "full_set_calibration_check": full_set.to_dict(),
            "leave_one_group_out_validation": {
                "summary": logo_summary,
                "folds": [f.to_dict() for f in logo_folds],
            },
            "warnings": _warnings(batch, logo_folds),
        },
    )
    return EvaluationRunResult(
        batch=batch,
        predicted=tuple(predicted),
        full_set=full_set,
        logo_folds=tuple(logo_folds),
        logo_summary=logo_summary,
        artifact_paths=paths,
        provider_name=getattr(provider, "name", "unknown"),
        runtimes_ms=tuple(runtimes_ms),
        audio_durations_s=tuple(durations_s),
        failures=tuple(failures),
    )


def _warnings(batch: LabeledBatch, logo_folds: Sequence[MultiFieldEvaluation]) -> list[str]:
    warnings: list[str] = []
    if batch.n_labeled < 10:
        warnings.append(
            f"Only {batch.n_labeled} labeled examples — metrics are noisy calibration checks."
        )
    if batch.n_groups < 2:
        warnings.append(
            "Fewer than 2 groups — leave-one-group-out validation is unavailable. "
            "Do not treat full-set metrics as validation."
        )
    if logo_folds:
        warnings.append(
            "Use leave_one_group_out_validation.summary for validation estimates; "
            "full_set_calibration_check is not a held-out score."
        )
    return warnings


def compare_experiments(
    batch_path: Path,
    *,
    experiment_ids: Sequence[str],
    settings: Settings | None = None,
    out_dir: Path | None = None,
    provider_factory: Callable[[str], _Analyzer] | None = None,
) -> dict[str, Any]:
    """
    Compare experiment providers.

    Winner selection (if any) uses LOGO mean tone macro-F1 only — never full-set
    memorization. If LOGO is unavailable, no winner is declared. Experiments that
    cannot load required real providers are recorded as unavailable and excluded
    from winner selection.
    """
    from app.evaluation.experiments import (
        EXPERIMENT_PROVIDER_IDS,
        build_experiment_provider,
    )
    from app.evaluation.provider_readiness import ExperimentUnavailableError

    settings = settings or get_settings()
    settings.ensure_runtime_dirs()
    out = out_dir or (settings.artifacts_dir / "experiments" / "provider_comparison")
    out.mkdir(parents=True, exist_ok=True)

    attach_map = {
        "baseline_v1": (False, False),
        "acoustic_emotion_only": (False, True),
        "semantic_only": (True, False),
        "hybrid_ensemble": (True, True),
    }

    results: dict[str, Any] = {}
    ranking_scores: list[tuple[str, float | None]] = []

    for exp_id in experiment_ids:
        if exp_id not in EXPERIMENT_PROVIDER_IDS and provider_factory is None:
            raise ValueError(f"Unknown experiment id: {exp_id}")
        attach_ling, attach_ser = attach_map.get(exp_id, (False, False))
        try:
            provider = (
                provider_factory(exp_id)
                if provider_factory
                else build_experiment_provider(
                    exp_id,
                    settings=settings,
                    attach_linguistic=attach_ling,
                    attach_acoustic_ser=attach_ser,
                    require_ready=True,
                )
            )
        except ExperimentUnavailableError as exc:
            ranking_scores.append((exp_id, None))
            results[exp_id] = {
                "status": "unavailable",
                "error": str(exc),
                "provider_diagnostics": exc.readiness.to_dict(),
                "logo_mean_tone_macro_f1": None,
                "note": (
                    "Required providers failed to load; experiment not scored as baseline."
                ),
            }
            continue

        exp_out = out / exp_id
        run = run_evaluation(
            batch_path,
            provider=provider,
            settings=settings,
            out_dir=exp_out,
            run_logo=True,
        )
        logo_f1 = (
            run.logo_summary["mean_tone_macro_f1"] if run.logo_summary else None
        )
        ranking_scores.append((exp_id, logo_f1))
        readiness = getattr(provider, "readiness", None)
        results[exp_id] = {
            "status": "evaluated",
            "provider": run.provider_name,
            "full_set_tone_macro_f1": run.full_set.emotional_tone.macro_f1,
            "full_set_tone_accuracy": run.full_set.emotional_tone.accuracy,
            "logo_mean_tone_macro_f1": logo_f1,
            "provider_diagnostics": (
                readiness.to_dict() if readiness is not None else None
            ),
            "artifacts": {k: str(v) for k, v in run.artifact_paths.items()},
            "disclaimer": (
                "full_set_* is a calibration check on the labeled batch, not validation. "
                "logo_mean_tone_macro_f1 is the validation estimate when available."
            ),
        }

    # Declare winner only from LOGO scores — never from full-set fit.
    scored = [(eid, score) for eid, score in ranking_scores if score is not None]
    if scored:
        scored.sort(key=lambda kv: kv[1], reverse=True)
        winner = scored[0][0]
        selection = {
            "winner": winner,
            "criterion": "leave_one_group_out_mean_tone_macro_f1",
            "ranking": [{"experiment": e, "logo_mean_tone_macro_f1": s} for e, s in scored],
            "note": "Winner chosen from held-out LOGO scores only — not training-set memorization.",
        }
    else:
        selection = {
            "winner": None,
            "criterion": None,
            "ranking": [],
            "note": (
                "No winner declared: leave-one-group-out unavailable (need ≥2 groups) "
                "or all compared experiments unavailable. Refusing to select based on "
                "full-set / training-set metrics."
            ),
        }

    comparison = {
        "experiments": results,
        "selection": selection,
        "batch": str(batch_path),
    }
    (out / "comparison.json").write_text(
        __import__("json").dumps(comparison, indent=2),
        encoding="utf-8",
    )
    (out / "notes.md").write_text(
        "\n".join(
            [
                "# Provider comparison",
                "",
                selection["note"],
                "",
                f"Winner: `{selection.get('winner')}`",
                "",
                "Full-set metrics are calibration checks only and must not be used to pick a winner.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return comparison
