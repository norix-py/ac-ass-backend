"""Experiment provider variants for offline comparison."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from app.config.settings import Settings, get_settings
from app.evaluation.provider_readiness import (
    ExperimentReadiness,
    ExperimentUnavailableError,
    assess_experiment_readiness,
    settings_for_experiment,
)
from app.inference.baseline_v1.provider import BaselineV1Provider
from app.inference.fusion import CalibrationConfig, EnsembleWeights, FusionEngine
from app.inference.orchestrator import (
    baseline_thresholds_from_settings,
)
from app.inference.non_emotion.pipeline import NonEmotionAnalyzer


EXPERIMENT_PROVIDER_IDS: tuple[str, ...] = (
    "baseline_v1",
    "semantic_only",
    "acoustic_emotion_only",
    "hybrid_ensemble",
)


def calibration_for_experiment(experiment_id: str, base: CalibrationConfig) -> CalibrationConfig:
    """Map experiment id → ensemble weights. Never encodes labeled-call outcomes."""
    from app.inference.fusion.config import FUSION_WEIGHT_PRESETS

    if experiment_id == "baseline_v1":
        # Prosody-dominant baseline (linguistic/SER weights near zero unless attached).
        return replace(
            base,
            weights=EnsembleWeights(linguistic=0.05, acoustic_ser=0.05, prosody=0.90).normalized(),
        )
    if experiment_id == "semantic_only":
        return replace(
            base,
            weights=EnsembleWeights(linguistic=0.90, acoustic_ser=0.05, prosody=0.05).normalized(),
        )
    if experiment_id == "acoustic_emotion_only":
        return replace(
            base,
            weights=EnsembleWeights(linguistic=0.05, acoustic_ser=0.90, prosody=0.05).normalized(),
        )
    if experiment_id == "hybrid_ensemble":
        # Predeclared ser_priority hybrid (not label-searched).
        return replace(base, weights=FUSION_WEIGHT_PRESETS["ser_priority"].normalized())
    raise ValueError(f"Unknown experiment provider id: {experiment_id}")


class ExperimentInferenceProvider:
    """
    Baseline V1 non-emotion + FusionEngine with experiment-specific weights.

    Optionally attaches linguistic / acoustic SER evidence when those channels
    are enabled for the experiment. Construction fails closed for B/C/D when
    required real models cannot be loaded (no silent baseline masquerade).
    """

    def __init__(
        self,
        experiment_id: str,
        *,
        settings: Settings | None = None,
        attach_linguistic: bool | None = None,
        attach_acoustic_ser: bool | None = None,
        readiness: ExperimentReadiness | None = None,
        require_ready: bool = True,
    ) -> None:
        if experiment_id not in EXPERIMENT_PROVIDER_IDS:
            raise ValueError(f"Unknown experiment_id: {experiment_id}")
        self.experiment_id = experiment_id
        base_settings = settings or get_settings()
        attach_ling = (
            base_settings.linguistic_enabled if attach_linguistic is None else attach_linguistic
        )
        attach_ser = (
            base_settings.acoustic_ser_enabled
            if attach_acoustic_ser is None
            else attach_acoustic_ser
        )
        # Flip settings flags so config helpers build real engines, not stubs.
        self.settings = settings_for_experiment(
            base_settings,
            attach_linguistic=bool(attach_ling),
            attach_acoustic_ser=bool(attach_ser),
        )
        self.name = experiment_id
        self.version = "0.3.0"
        self.attach_linguistic = bool(attach_ling)
        self.attach_acoustic_ser = bool(attach_ser)

        letter = {
            "baseline_v1": "A",
            "acoustic_emotion_only": "B",
            "semantic_only": "C",
            "hybrid_ensemble": "D",
        }.get(experiment_id, "?")

        if readiness is None:
            readiness = assess_experiment_readiness(
                letter=letter,
                experiment_id=experiment_id,
                attach_linguistic=self.attach_linguistic,
                attach_acoustic_ser=self.attach_acoustic_ser,
                settings=self.settings,
            )
        self.readiness = readiness
        if require_ready and not readiness.ready:
            raise ExperimentUnavailableError(
                readiness.error or f"Experiment {experiment_id} unavailable",
                readiness=readiness,
            )

        cal = calibration_for_experiment(experiment_id, self.settings.calibration_config())
        self._inner = BaselineV1Provider(
            thresholds=baseline_thresholds_from_settings(self.settings),
            feature_config=self.settings.feature_config(),
            non_emotion=NonEmotionAnalyzer(
                thresholds=self.settings.non_emotion_thresholds(),
                feature_config=self.settings.feature_config(),
            ),
            calibration=cal,
            fusion=FusionEngine(cal),
            settings=self.settings,
            attach_linguistic=self.attach_linguistic,
            attach_acoustic_ser=self.attach_acoustic_ser,
            strict_models=bool(self.settings.strict_models),
        )

    def analyze(self, clip, *, include_evidence: bool = False, timings=None):
        result, evidence = self._inner.analyze(
            clip,
            include_evidence=include_evidence,
            timings=timings,
        )
        if evidence is not None:
            evidence.provider_name = self.name
            evidence.provider_version = self.version
        return result, evidence

    def provider_diagnostics(self) -> dict[str, Any]:
        return self.readiness.to_dict()


def build_experiment_provider(
    experiment_id: str,
    *,
    settings: Settings | None = None,
    attach_linguistic: bool | None = None,
    attach_acoustic_ser: bool | None = None,
    require_ready: bool = True,
) -> ExperimentInferenceProvider:
    return ExperimentInferenceProvider(
        experiment_id,
        settings=settings,
        attach_linguistic=attach_linguistic,
        attach_acoustic_ser=attach_acoustic_ser,
        require_ready=require_ready,
    )
