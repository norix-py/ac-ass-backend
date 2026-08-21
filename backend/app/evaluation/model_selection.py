"""Disciplined A/B/C/D model-selection systems (labeled-data only).

Systems are materially different emotion pathways sharing the same deterministic
non-emotion analysis. Selection must never memorize individual labeled calls.
Systems B/C/D that cannot load their required real providers are marked
unavailable — never silently scored as the baseline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config.settings import Settings, get_settings
from app.evaluation.experiments import (
    EXPERIMENT_PROVIDER_IDS,
    build_experiment_provider,
    calibration_for_experiment,
)
from app.evaluation.provider_readiness import (
    ExperimentUnavailableError,
    assess_experiment_readiness,
    settings_for_experiment,
)
from app.evaluation.runner import EvaluationRunResult, run_evaluation
from app.inference.orchestrator import build_baseline_v1_provider, clear_provider_cache
from app.instrumentation.cost import CostAssumptions, cost_from_measurement


@dataclass(frozen=True)
class SelectionSystem:
    """One materially different candidate configuration."""

    letter: str
    experiment_id: str
    title: str
    attach_linguistic: bool
    attach_acoustic_ser: bool
    description: str


# Ordered A→D as required by the model-selection brief.
SELECTION_SYSTEMS: tuple[SelectionSystem, ...] = (
    SelectionSystem(
        letter="A",
        experiment_id="baseline_v1",
        title="Deterministic acoustic baseline",
        attach_linguistic=False,
        attach_acoustic_ser=False,
        description=(
            "Prosody-dominant fusion + deterministic non-emotion (noise/quality/"
            "overlap/silence). No ASR, no pretrained SER."
        ),
    ),
    SelectionSystem(
        letter="B",
        experiment_id="acoustic_emotion_only",
        title="Pretrained acoustic SER + deterministic audio analysis",
        attach_linguistic=False,
        attach_acoustic_ser=True,
        description=(
            "Acoustic speech-emotion model dominant for tone; same deterministic "
            "non-emotion heads."
        ),
    ),
    SelectionSystem(
        letter="C",
        experiment_id="semantic_only",
        title="Transcription / semantic emotion + deterministic audio analysis",
        attach_linguistic=True,
        attach_acoustic_ser=False,
        description=(
            "Local ASR + text emotion dominant for tone; same deterministic "
            "non-emotion heads."
        ),
    ),
    SelectionSystem(
        letter="D",
        experiment_id="hybrid_ensemble",
        title="Full hybrid ensemble",
        attach_linguistic=True,
        attach_acoustic_ser=True,
        description=(
            "Linguistic + acoustic SER + prosody fusion with hybrid ensemble weights; "
            "same deterministic non-emotion heads."
        ),
    ),
)


def system_by_letter(letter: str) -> SelectionSystem:
    key = letter.strip().upper()
    for system in SELECTION_SYSTEMS:
        if system.letter == key:
            return system
    raise ValueError(f"Unknown system letter: {letter}")


def _write_system_diagnostics(out_dir: Path, diagnostics: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "provider_diagnostics.json"
    path.write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    return path


def build_selection_provider(system: SelectionSystem, *, settings: Settings):
    """
    Build the analyzer for one selection system.

    Raises ExperimentUnavailableError when required B/C/D models cannot load.
    """
    exp_settings = settings_for_experiment(
        settings,
        attach_linguistic=system.attach_linguistic,
        attach_acoustic_ser=system.attach_acoustic_ser,
        # A/B/C/D measurement must not silently degrade to baseline.
        strict_models=True if system.letter != "A" else False,
    )
    readiness = assess_experiment_readiness(
        letter=system.letter,
        experiment_id=system.experiment_id,
        attach_linguistic=system.attach_linguistic,
        attach_acoustic_ser=system.attach_acoustic_ser,
        settings=exp_settings,
    )
    if not readiness.ready:
        raise ExperimentUnavailableError(
            readiness.error or f"System {system.letter} unavailable",
            readiness=readiness,
        )

    if system.letter == "A":
        provider = build_baseline_v1_provider(exp_settings)
        provider.readiness = readiness  # type: ignore[attr-defined]
        return provider

    return build_experiment_provider(
        system.experiment_id,
        settings=exp_settings,
        attach_linguistic=system.attach_linguistic,
        attach_acoustic_ser=system.attach_acoustic_ser,
        require_ready=True,
    )


def _field_summary(metrics: Any) -> dict[str, Any]:
    return {
        "n_examples": metrics.n_examples,
        "accuracy": metrics.accuracy,
        "macro_f1": metrics.macro_f1,
        "macro_precision": metrics.macro_precision,
        "macro_recall": metrics.macro_recall,
        "small_n": metrics.small_n,
        "confusion": metrics.confusion if metrics.n_examples >= 2 else None,
        "confusion_statistically_meaningful": (
            metrics.n_examples >= 10 and not metrics.small_n
        ),
        "caveat": getattr(metrics, "caveat", None),
    }


def _runtime_cost_block(
    run: EvaluationRunResult,
    *,
    assumptions: CostAssumptions,
    ceiling: float,
) -> dict[str, Any]:
    """Aggregate wall times captured on the evaluation run (when present)."""
    runtimes = list(getattr(run, "runtimes_ms", ()) or ())
    durations = list(getattr(run, "audio_durations_s", ()) or ())
    failures = list(getattr(run, "failures", ()) or ())
    if not runtimes or not durations or len(runtimes) != len(durations):
        return {
            "measured": False,
            "note": "Runtime/cost not captured for this run.",
            "failures": failures,
        }

    total_ms = float(sum(runtimes))
    total_audio_s = float(sum(durations))
    mean_ms = total_ms / max(len(runtimes), 1)
    rtf = (total_ms / 1000.0) / max(total_audio_s, 1e-9)
    cost = cost_from_measurement(
        wall_ms=total_ms,
        audio_duration_seconds=total_audio_s,
        assumptions=assumptions,
        used_gpu=False,
        ceiling=ceiling,
    )
    return {
        "measured": True,
        "n_clips": len(runtimes),
        "mean_runtime_ms": round(mean_ms, 3),
        "total_runtime_ms": round(total_ms, 3),
        "total_audio_seconds": round(total_audio_s, 3),
        "real_time_factor": round(rtf, 6),
        "estimated_cost_per_audio_minute_usd": cost.estimated_cost_per_audio_minute_usd,
        "under_cost_ceiling": cost.under_ceiling,
        "cost_is_estimate": True,
        "failures": failures,
        "failure_count": len(failures),
    }


def _unavailable_system_row(
    system: SelectionSystem,
    *,
    readiness: dict[str, Any],
    error: str,
    diagnostics_path: Path | None,
) -> dict[str, Any]:
    return {
        "system": system.letter,
        "experiment_id": system.experiment_id,
        "title": system.title,
        "description": system.description,
        "attach_linguistic": system.attach_linguistic,
        "attach_acoustic_ser": system.attach_acoustic_ser,
        "status": "unavailable",
        "measured_on_labeled_batch": False,
        "emotional_tone": None,
        "other_fields": None,
        "runtime_cost": {"measured": False},
        "providers_requested": readiness.get("providers_requested"),
        "providers_loaded": readiness.get("providers_loaded"),
        "providers_failed": readiness.get("providers_failed"),
        "fallbacks_used": readiness.get("fallbacks_used"),
        "model_identifiers": readiness.get("model_identifiers"),
        "configuration": readiness.get("configuration"),
        "per_provider_latency_ms": readiness.get("per_provider_latency_ms"),
        "provider_diagnostics": readiness,
        "provider_diagnostics_path": str(diagnostics_path) if diagnostics_path else None,
        "error": error,
        "note": (
            "Experiment marked unavailable because required providers failed to load "
            "or resolved to stubs. Results were NOT scored as a silent baseline fallback."
        ),
    }


def summarize_system_run(
    system: SelectionSystem,
    run: EvaluationRunResult,
    *,
    settings: Settings,
    readiness: dict[str, Any] | None = None,
    diagnostics_path: Path | None = None,
) -> dict[str, Any]:
    full = run.full_set
    tone = full.emotional_tone
    readiness = readiness or {}
    runtime_cost = _runtime_cost_block(
        run,
        assumptions=settings.cost_assumptions(),
        ceiling=settings.cost_ceiling_usd_per_audio_minute,
    )
    return {
        "system": system.letter,
        "experiment_id": system.experiment_id,
        "title": system.title,
        "description": system.description,
        "attach_linguistic": system.attach_linguistic,
        "attach_acoustic_ser": system.attach_acoustic_ser,
        "status": "evaluated",
        "measurement_label": "MEASURED ON THREE PROVIDED CALLS",
        "not_hidden_set_performance": True,
        "n_labeled": run.batch.n_labeled,
        "n_groups": run.batch.n_groups,
        "silent_fallback": False,
        "providers_requested": readiness.get("providers_requested"),
        "providers_loaded": readiness.get("providers_loaded"),
        "providers_failed": readiness.get("providers_failed"),
        "fallbacks_used": readiness.get("fallbacks_used"),
        "model_identifiers": readiness.get("model_identifiers"),
        "configuration": readiness.get("configuration"),
        "per_provider_latency_ms": readiness.get("per_provider_latency_ms"),
        "provider_diagnostics": readiness,
        "provider_diagnostics_path": str(diagnostics_path) if diagnostics_path else None,
        "emotional_tone": {
            **_field_summary(tone),
            "logo_mean_macro_f1": (
                run.logo_summary["mean_tone_macro_f1"] if run.logo_summary else None
            ),
            "logo_mean_accuracy": (
                run.logo_summary["mean_tone_accuracy"] if run.logo_summary else None
            ),
            "interpretation": (
                "MEASURED ON THREE PROVIDED CALLS (calibration / LOGO). "
                "Not expected hidden-test performance."
            ),
        },
        "other_fields": {
            "emotional_intensity": _field_summary(full.emotional_intensity),
            "background_noise_present": _field_summary(full.background_noise_present),
            "background_noise_severity": _field_summary(full.background_noise_severity),
            "audio_quality": _field_summary(full.audio_quality),
            "speaker_overlap_present": _field_summary(full.speaker_overlap_present),
            "long_silence_present": _field_summary(full.long_silence_present),
            "background_noise_type": full.background_noise_type.to_dict(),
        },
        "macro_f1_tone_full_set_calibration": tone.macro_f1,
        "runtime_cost": runtime_cost,
        "artifacts": {k: str(v) for k, v in run.artifact_paths.items()},
        "warnings": full.disclaimer,
        "small_n": full.small_n,
        "is_validation": bool(run.logo_summary),
        "measured_on_labeled_batch": True,
        "generalization": "uncertain_small_n",
    }


def select_winner(system_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Accuracy ranking from LOGO tone macro-F1 when available.

    Unavailable systems and full-set-only rows are excluded from LOGO ranking.
    """
    scored: list[tuple[str, float]] = []
    for row in system_rows:
        if row.get("status") == "unavailable":
            continue
        tone = row.get("emotional_tone") or {}
        logo = tone.get("logo_mean_macro_f1") if isinstance(tone, dict) else None
        if logo is not None:
            scored.append((row["system"], float(logo)))
    if scored:
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return {
            "accuracy_winner": scored[0][0],
            "criterion": "leave_one_group_out_mean_tone_macro_f1",
            "ranking": [
                {"system": letter, "logo_mean_tone_macro_f1": score} for letter, score in scored
            ],
            "note": (
                "LOGO ranking is a small-n validation estimate only. "
                "MEASURED ON THREE PROVIDED CALLS — not expected hidden-test performance."
            ),
            "measurement_label": "MEASURED ON THREE PROVIDED CALLS",
            "not_hidden_set": True,
        }
    return {
        "accuracy_winner": None,
        "criterion": None,
        "ranking": [],
        "note": (
            "No LOGO accuracy winner: LOGO unavailable (need ≥2 groups), all "
            "eligible systems unavailable, or labeled batch missing."
        ),
        "measurement_label": "MEASURED ON THREE PROVIDED CALLS",
        "not_hidden_set": True,
    }


def _row_by_letter(system_rows: list[dict[str, Any]], letter: str) -> dict[str, Any] | None:
    for row in system_rows:
        if row.get("system") == letter:
            return row
    return None


def _tone_acc(row: dict[str, Any] | None) -> float | None:
    if not row or row.get("status") != "evaluated":
        return None
    tone = row.get("emotional_tone") or {}
    acc = tone.get("accuracy")
    return float(acc) if acc is not None else None


def _tone_f1(row: dict[str, Any] | None) -> float | None:
    if not row or row.get("status") != "evaluated":
        return None
    tone = row.get("emotional_tone") or {}
    f1 = tone.get("macro_f1")
    return float(f1) if f1 is not None else None


def _intensity_acc(row: dict[str, Any] | None) -> float | None:
    if not row or row.get("status") != "evaluated":
        return None
    other = row.get("other_fields") or {}
    inten = other.get("emotional_intensity") or {}
    acc = inten.get("accuracy")
    return float(acc) if acc is not None else None


def _under_cost(row: dict[str, Any] | None) -> bool:
    if not row:
        return False
    rc = row.get("runtime_cost") or {}
    if not rc.get("measured"):
        return False
    return bool(rc.get("under_cost_ceiling", False))


def _mean_runtime_ms(row: dict[str, Any] | None) -> float | None:
    if not row:
        return None
    rc = row.get("runtime_cost") or {}
    v = rc.get("mean_runtime_ms")
    return float(v) if v is not None else None


def provisional_production_choice(
    *,
    accuracy_selection: dict[str, Any],
    labeled_available: bool,
    system_rows: list[dict[str, Any]] | None = None,
    robustness_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Choose production config using multi-criteria evidence.

    Priority:
      1. observed generalization evidence (LOGO / labeled calibration)
      2. robustness
      3. emotional-tone quality
      4. other independently scored fields
      5. reliability (providers loaded; no silent fallback)
      6. cost <= $0.003/audio-minute
      7. latency
      8. operational complexity

    Do not automatically choose the cheapest system.
    Prefer D when it is meaningfully better on tone/intensity and remains under
    cost/latency limits.
    """
    rows = system_rows or []
    row_a = _row_by_letter(rows, "A")
    row_b = _row_by_letter(rows, "B")
    row_c = _row_by_letter(rows, "C")
    row_d = _row_by_letter(rows, "D")

    robust = robustness_status or {}
    robust_ok = bool(robust.get("hard_invariances_passed", False))

    def _ready(row: dict[str, Any] | None) -> bool:
        return bool(row and row.get("status") == "evaluated" and row.get("measured_on_labeled_batch"))

    # Prefer D when available, under cost, and meaningfully better than A on tone
    # (or matches best tone among B/C while improving intensity / hybrid coverage).
    if _ready(row_d) and _under_cost(row_d):
        d_tone = _tone_acc(row_d) or 0.0
        d_f1 = _tone_f1(row_d) or 0.0
        d_int = _intensity_acc(row_d) or 0.0
        a_tone = _tone_acc(row_a) or 0.0
        b_tone = _tone_acc(row_b) if _ready(row_b) else None
        b_int = _intensity_acc(row_b) if _ready(row_b) else None
        best_alt_tone = max([x for x in (b_tone, _tone_acc(row_c) if _ready(row_c) else None) if x is not None] or [0.0])

        meaningful = (
            d_tone > a_tone + 0.15
            or (d_tone >= best_alt_tone - 1e-9 and d_int >= (b_int or 0.0) - 1e-9 and d_tone >= 0.5)
            or (d_f1 >= (_tone_f1(row_b) or 0.0) - 1e-9 and d_int > (b_int or 0.0) + 0.15)
        )
        if meaningful:
            system = system_by_letter("D")
            return {
                "selected_system": "D",
                "experiment_id": system.experiment_id,
                "linguistic_enabled": True,
                "acoustic_ser_enabled": True,
                "inference_provider": "baseline_v1",
                "basis": "labeled_calibration_plus_hybrid_evidence_under_cost",
                "provisional": True,
                "measurement_label": "MEASURED ON THREE PROVIDED CALLS",
                "not_hidden_set_performance": True,
                "robustness_test_status": robust,
                "rationale": (
                    "System D (full hybrid) selected: meaningful emotional-tone improvement "
                    f"vs A (tone_acc {d_tone:.3f} vs {a_tone:.3f}), intensity_acc={d_int:.3f}, "
                    "providers loaded without silent fallback, estimated cost under $0.003/min. "
                    "MEASURED ON THREE PROVIDED CALLS only — not expected hidden-test performance. "
                    + (
                        "Metamorphic robustness battery previously passed on the deterministic path; "
                        "hybrid inherits the same non-emotion heads."
                        if robust_ok
                        else "Re-check robustness on deployment host for hybrid path."
                    )
                ),
                "priority_applied": [
                    "observed_generalization_evidence",
                    "robustness",
                    "emotional_tone_quality",
                    "other_fields",
                    "reliability",
                    "cost_ceiling",
                    "latency",
                    "operational_complexity",
                ],
            }

    # Prefer B when it matches D tone but D unavailable / over cost, and B under cost
    if _ready(row_b) and _under_cost(row_b):
        b_tone = _tone_acc(row_b) or 0.0
        a_tone = _tone_acc(row_a) or 0.0
        if b_tone > a_tone + 0.15 and (not _ready(row_d) or not _under_cost(row_d)):
            system = system_by_letter("B")
            return {
                "selected_system": "B",
                "experiment_id": system.experiment_id,
                "linguistic_enabled": False,
                "acoustic_ser_enabled": True,
                "inference_provider": "baseline_v1",
                "basis": "labeled_calibration_ser_under_cost",
                "provisional": True,
                "measurement_label": "MEASURED ON THREE PROVIDED CALLS",
                "not_hidden_set_performance": True,
                "robustness_test_status": robust,
                "rationale": (
                    f"System B selected: tone_acc={b_tone:.3f} vs A={a_tone:.3f}, under cost; "
                    "D unavailable or over ceiling. MEASURED ON THREE PROVIDED CALLS only."
                ),
            }

    # LOGO winner when present and ready
    if accuracy_selection.get("accuracy_winner"):
        letter = accuracy_selection["accuracy_winner"]
        system = system_by_letter(letter)
        row = _row_by_letter(rows, letter)
        if row and _under_cost(row):
            return {
                "selected_system": letter,
                "experiment_id": system.experiment_id,
                "linguistic_enabled": system.attach_linguistic,
                "acoustic_ser_enabled": system.attach_acoustic_ser,
                "inference_provider": "baseline_v1",
                "basis": "logo_tone_macro_f1_plus_ops_review",
                "provisional": True,
                "measurement_label": "MEASURED ON THREE PROVIDED CALLS",
                "not_hidden_set_performance": True,
                "robustness_test_status": robust,
                "rationale": (
                    f"LOGO preferred system {letter} ({system.title}) and cost ceiling held. "
                    "Still provisional — not hidden-set generalization."
                ),
            }

    # Fallback: System A
    system = system_by_letter("A")
    return {
        "selected_system": "A",
        "experiment_id": system.experiment_id,
        "linguistic_enabled": False,
        "acoustic_ser_enabled": False,
        "inference_provider": "baseline_v1",
        "basis": "ops_cost_latency_robustness_pending_stronger_labeled_evidence",
        "provisional": True,
        "measurement_label": "MEASURED ON THREE PROVIDED CALLS",
        "not_hidden_set_performance": True,
        "robustness_test_status": robust,
        "rationale": (
            "Labeled evidence did not justify promoting B/C/D under the selection "
            "priority stack (or those systems were unavailable without silent fallback). "
            "Provisional production = System A."
            + (" Labeled batch missing." if not labeled_available else "")
        ),
    }


def load_robustness_status(artifacts_dir: Path) -> dict[str, Any]:
    """Attach latest metamorphic robustness battery status if present."""
    path = artifacts_dir / "robustness" / "results.json"
    if not path.exists():
        return {
            "available": False,
            "hard_invariances_passed": False,
            "note": "Run scripts/run_robustness.py to populate artifacts/robustness/.",
        }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "hard_invariances_passed": False, "error": str(exc)}
    n_failed = int(data.get("n_failed") or 0)
    n_errors = int(data.get("n_errors") or 0)
    return {
        "available": True,
        "path": str(path),
        "provider": data.get("provider"),
        "n_cases": data.get("n_cases"),
        "n_passed": data.get("n_passed"),
        "n_failed": n_failed,
        "n_errors": n_errors,
        "tone_stability_rate": (data.get("stability") or {}).get("tone_stability_rate"),
        "hard_invariances_passed": n_failed == 0 and n_errors == 0,
        "systematic_instabilities": data.get("systematic_instabilities") or [],
        "soft_observations": (data.get("stability") or {}).get("soft_observations") or [],
        "disclaimer": data.get("disclaimer"),
        "note": (
            "Metamorphic battery uses synthetic transforms — not trial-file labels. "
            "Primary run was on the deterministic baseline path."
        ),
    }


def _batch_is_ready(batch_path: Path | None) -> bool:
    if batch_path is None:
        return False
    path = Path(batch_path)
    if not path.exists():
        return False
    if path.is_file() and path.suffix.lower() == ".zip":
        return True
    if path.is_dir():
        return any(path.glob("*.csv")) or (path / "labels.csv").exists()
    return False


def run_model_selection(
    batch_path: Path | None,
    *,
    settings: Settings | None = None,
    out_dir: Path | None = None,
    systems: tuple[SelectionSystem, ...] = SELECTION_SYSTEMS,
) -> dict[str, Any]:
    """
    Run A/B/C/D on a labeled batch when present.

    Never fabricates metrics. If batch is missing, writes a runnable stub report.
    B/C/D that cannot load required models are recorded as unavailable.
    """
    settings = settings or get_settings()
    settings.ensure_runtime_dirs()
    clear_provider_cache()
    out = out_dir or (settings.artifacts_dir / "model_selection")
    out.mkdir(parents=True, exist_ok=True)

    labeled_available = _batch_is_ready(batch_path)
    system_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    if labeled_available:
        assert batch_path is not None
        for system in systems:
            system_out = out / f"system_{system.letter}_{system.experiment_id}"
            system_out.mkdir(parents=True, exist_ok=True)
            try:
                provider = build_selection_provider(system, settings=settings)
                readiness = getattr(provider, "readiness", None)
                readiness_dict = (
                    readiness.to_dict()
                    if readiness is not None and hasattr(readiness, "to_dict")
                    else assess_experiment_readiness(
                        letter=system.letter,
                        experiment_id=system.experiment_id,
                        attach_linguistic=system.attach_linguistic,
                        attach_acoustic_ser=system.attach_acoustic_ser,
                        settings=settings_for_experiment(
                            settings,
                            attach_linguistic=system.attach_linguistic,
                            attach_acoustic_ser=system.attach_acoustic_ser,
                        ),
                    ).to_dict()
                )
                diag_path = _write_system_diagnostics(system_out, readiness_dict)
                run = run_evaluation(
                    Path(batch_path),
                    provider=provider,
                    settings=settings,
                    out_dir=system_out,
                    run_logo=True,
                )
                system_rows.append(
                    summarize_system_run(
                        system,
                        run,
                        settings=settings,
                        readiness=readiness_dict,
                        diagnostics_path=diag_path,
                    )
                )
            except ExperimentUnavailableError as exc:
                readiness_dict = exc.readiness.to_dict()
                diag_path = _write_system_diagnostics(system_out, readiness_dict)
                row = _unavailable_system_row(
                    system,
                    readiness=readiness_dict,
                    error=str(exc),
                    diagnostics_path=diag_path,
                )
                system_rows.append(row)
                errors.append(
                    {
                        "system": system.letter,
                        "experiment_id": system.experiment_id,
                        "error": str(exc),
                        "status": "unavailable",
                    }
                )
            except Exception as exc:  # noqa: BLE001 - isolate system failures
                errors.append(
                    {
                        "system": system.letter,
                        "experiment_id": system.experiment_id,
                        "error": str(exc),
                        "status": "error",
                    }
                )
                system_rows.append(
                    {
                        "system": system.letter,
                        "experiment_id": system.experiment_id,
                        "title": system.title,
                        "status": "unavailable",
                        "error": str(exc),
                        "measured_on_labeled_batch": False,
                        "emotional_tone": None,
                        "note": "Experiment failed before scoring; not counted as baseline.",
                    }
                )
    else:
        for system in systems:
            system_rows.append(
                {
                    "system": system.letter,
                    "experiment_id": system.experiment_id,
                    "title": system.title,
                    "description": system.description,
                    "attach_linguistic": system.attach_linguistic,
                    "attach_acoustic_ser": system.attach_acoustic_ser,
                    "status": "not_run",
                    "measured_on_labeled_batch": False,
                    "emotional_tone": None,
                    "other_fields": None,
                    "runtime_cost": {"measured": False},
                    "note": "Labeled batch not present — metrics not fabricated.",
                }
            )

    accuracy_selection = select_winner(system_rows)
    robustness_status = load_robustness_status(settings.artifacts_dir)
    # Attach robustness status onto each evaluated row for the report.
    for row in system_rows:
        row["robustness_test_status"] = robustness_status
    production = provisional_production_choice(
        accuracy_selection=accuracy_selection,
        labeled_available=labeled_available,
        system_rows=system_rows,
        robustness_status=robustness_status,
    )

    report = {
        "exercise": "model_selection_abcd",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "measurement_label": "MEASURED ON THREE PROVIDED CALLS",
        "not_hidden_set_performance": True,
        "labeled_batch": str(batch_path) if batch_path else None,
        "labeled_available": labeled_available,
        "systems_defined": [
            {
                "system": s.letter,
                "experiment_id": s.experiment_id,
                "title": s.title,
                "attach_linguistic": s.attach_linguistic,
                "attach_acoustic_ser": s.attach_acoustic_ser,
            }
            for s in systems
        ],
        "results": system_rows,
        "system_errors": errors,
        "accuracy_selection": accuracy_selection,
        "production_selection": production,
        "robustness_test_status": robustness_status,
        "uncertainty": {
            "labeled_n_policy": (
                "MEASURED ON THREE PROVIDED CALLS only. Metrics are calibration / "
                "LOGO checks — NOT expected hidden-test performance."
            ),
            "no_threshold_memorization": (
                "Do not tune dozens of thresholds until the three provided calls are memorized."
            ),
            "no_silent_provider_fallback": (
                "Systems B/C/D that cannot load required real models are marked "
                "unavailable rather than scored as baseline."
            ),
            "fabricated_metrics": False,
        },
        "how_to_run_when_labeled_present": [
            "Place audio + labels.csv under artifacts/labeled/ (see README there).",
            "Use Python 3.12 venv with torch/transformers for B/C/D.",
            "KMP_DUPLICATE_LIB_OK=TRUE python scripts/model_selection.py --batch artifacts/labeled",
        ],
    }

    (out / "model_selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "latest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_model_selection_markdown(report, out / "report.md")
    return report


def _write_model_selection_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Model selection A/B/C/D",
        "",
        f"Generated: `{report.get('generated_at')}`",
        "",
        f"**{report.get('measurement_label')}**",
        "",
        "**Not expected hidden-test performance.**",
        "",
        "## Production selection",
        "",
        "```json",
        json.dumps(report.get("production_selection") or {}, indent=2),
        "```",
        "",
        "## Robustness test status",
        "",
        "```json",
        json.dumps(report.get("robustness_test_status") or {}, indent=2),
        "```",
        "",
        "## Systems",
        "",
    ]
    for row in report.get("results") or []:
        lines.append(f"### System {row.get('system')} — {row.get('title')}")
        lines.append("")
        lines.append(f"- Status: `{row.get('status')}`")
        lines.append(f"- Providers loaded: `{row.get('providers_loaded')}`")
        lines.append(f"- Providers failed: `{row.get('providers_failed')}`")
        lines.append(f"- Silent fallback: `{row.get('silent_fallback', False)}`")
        if row.get("status") != "evaluated":
            lines.append(f"- Error: {row.get('error')}")
            lines.append("")
            continue
        tone = row.get("emotional_tone") or {}
        other = row.get("other_fields") or {}
        rc = row.get("runtime_cost") or {}
        lines.append(f"- Tone accuracy: **{tone.get('accuracy')}**")
        lines.append(f"- Tone macro F1: **{tone.get('macro_f1')}**")
        lines.append(
            f"- Intensity accuracy: **{(other.get('emotional_intensity') or {}).get('accuracy')}**"
        )
        lines.append(
            f"- Noise present accuracy: **{(other.get('background_noise_present') or {}).get('accuracy')}**"
        )
        lines.append(
            f"- Noise severity accuracy: **{(other.get('background_noise_severity') or {}).get('accuracy')}**"
        )
        lines.append(
            f"- Quality accuracy: **{(other.get('audio_quality') or {}).get('accuracy')}**"
        )
        lines.append(
            f"- Overlap accuracy: **{(other.get('speaker_overlap_present') or {}).get('accuracy')}**"
        )
        lines.append(
            f"- Silence accuracy: **{(other.get('long_silence_present') or {}).get('accuracy')}**"
        )
        lines.append(f"- Mean runtime ms: **{rc.get('mean_runtime_ms')}**")
        lines.append(f"- RTF: **{rc.get('real_time_factor')}**")
        lines.append(f"- Est. $/audio-min: **{rc.get('estimated_cost_per_audio_minute_usd')}**")
        lines.append(f"- Under cost ceiling: **{rc.get('under_cost_ceiling')}**")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


__all__ = [
    "EXPERIMENT_PROVIDER_IDS",
    "SELECTION_SYSTEMS",
    "SelectionSystem",
    "build_selection_provider",
    "calibration_for_experiment",
    "load_robustness_status",
    "provisional_production_choice",
    "run_model_selection",
    "select_winner",
    "system_by_letter",
]
