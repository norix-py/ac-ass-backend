"""Classification metrics for evaluation. Small-n aware — never overclaim."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from app.domain.schema import (
    AudioQuality,
    BackgroundNoiseSeverity,
    EmotionalIntensity,
    EmotionalTone,
    PredictionResult,
)


TONES: tuple[str, ...] = tuple(t.value for t in EmotionalTone)
INTENSITIES: tuple[str, ...] = tuple(i.value for i in EmotionalIntensity)
NOISE_SEVERITIES: tuple[str, ...] = tuple(s.value for s in BackgroundNoiseSeverity)
QUALITIES: tuple[str, ...] = tuple(q.value for q in AudioQuality)
BINARY_LABELS: tuple[str, ...] = ("false", "true")

# Below this, per-class rates are especially noisy.
SMALL_N_THRESHOLD = 10


@dataclass(frozen=True)
class ConfusionMatrix:
    labels: tuple[str, ...]
    matrix: dict[str, dict[str, int]]

    def to_dict(self) -> dict[str, dict[str, int]]:
        return {row: dict(cols) for row, cols in self.matrix.items()}

    def to_rows(self) -> list[dict[str, str | int]]:
        """Flatten for CSV: true_label, pred_label, count."""
        rows: list[dict[str, str | int]] = []
        for true_label in self.labels:
            for pred_label in self.labels:
                rows.append(
                    {
                        "true_label": true_label,
                        "pred_label": pred_label,
                        "count": self.matrix[true_label][pred_label],
                    }
                )
        return rows


@dataclass(frozen=True)
class ClassificationMetrics:
    """Suitable metrics for a single categorical / binary field."""

    field: str
    n_examples: int
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    per_class_precision: dict[str, float]
    per_class_recall: dict[str, float]
    per_class_f1: dict[str, float]
    support: dict[str, int]
    confusion: dict[str, dict[str, int]]
    labels: tuple[str, ...]
    small_n: bool = False
    caveat: str | None = None

    def to_dict(self) -> dict:
        payload = {
            "field": self.field,
            "n_examples": self.n_examples,
            "accuracy": self.accuracy,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "per_class_precision": dict(self.per_class_precision),
            "per_class_recall": dict(self.per_class_recall),
            "per_class_f1": dict(self.per_class_f1),
            "support": dict(self.support),
            "confusion": self.confusion,
            "labels": list(self.labels),
            "small_n": self.small_n,
        }
        if self.caveat:
            payload["caveat"] = self.caveat
        return payload


@dataclass(frozen=True)
class NoiseTypeMetrics:
    """Open-text noise type — do not treat exact-string accuracy as semantic truth."""

    n_both_present: int
    exact_match_rate: float | None
    normalized_match_rate: float | None
    mean_token_jaccard: float | None
    caveat: str = (
        "background_noise_type is open text. Exact-string accuracy is not always "
        "semantically meaningful; treat these rates as rough string similarity only."
    )

    def to_dict(self) -> dict:
        return {
            "n_both_present": self.n_both_present,
            "exact_match_rate": self.exact_match_rate,
            "normalized_match_rate": self.normalized_match_rate,
            "mean_token_jaccard": self.mean_token_jaccard,
            "caveat": self.caveat,
        }


@dataclass(frozen=True)
class EvaluationSummary:
    """Legacy tone-only summary (kept for calibrate_fusion compatibility)."""

    n_examples: int
    accuracy: float
    macro_f1: float
    per_class_f1: dict[str, float]
    confusion: dict[str, dict[str, int]]
    mean_confidence: float
    confidence_when_correct: float
    confidence_when_incorrect: float

    def to_dict(self) -> dict:
        return {
            "n_examples": self.n_examples,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "per_class_f1": dict(self.per_class_f1),
            "confusion": self.confusion,
            "mean_confidence": self.mean_confidence,
            "confidence_when_correct": self.confidence_when_correct,
            "confidence_when_incorrect": self.confidence_when_incorrect,
        }


@dataclass(frozen=True)
class MultiFieldEvaluation:
    """Full contract-field evaluation for a labeled set."""

    n_examples: int
    n_groups: int
    split: str  # e.g. full_set | leave_one_group_out | held_out
    is_validation: bool
    is_training_set_report: bool
    small_n: bool
    disclaimer: str
    emotional_tone: ClassificationMetrics
    emotional_intensity: ClassificationMetrics
    background_noise_present: ClassificationMetrics
    background_noise_severity: ClassificationMetrics
    audio_quality: ClassificationMetrics
    speaker_overlap_present: ClassificationMetrics
    long_silence_present: ClassificationMetrics
    background_noise_type: NoiseTypeMetrics
    mean_confidence: float
    confidence_when_tone_correct: float
    confidence_when_tone_incorrect: float
    extras: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "n_examples": self.n_examples,
            "n_groups": self.n_groups,
            "split": self.split,
            "is_validation": self.is_validation,
            "is_training_set_report": self.is_training_set_report,
            "small_n": self.small_n,
            "disclaimer": self.disclaimer,
            "fields": {
                "emotional_tone": self.emotional_tone.to_dict(),
                "emotional_intensity": self.emotional_intensity.to_dict(),
                "background_noise_present": self.background_noise_present.to_dict(),
                "background_noise_severity": self.background_noise_severity.to_dict(),
                "audio_quality": self.audio_quality.to_dict(),
                "speaker_overlap_present": self.speaker_overlap_present.to_dict(),
                "long_silence_present": self.long_silence_present.to_dict(),
                "background_noise_type": self.background_noise_type.to_dict(),
            },
            "mean_confidence": self.mean_confidence,
            "confidence_when_tone_correct": self.confidence_when_tone_correct,
            "confidence_when_tone_incorrect": self.confidence_when_tone_incorrect,
            "extras": dict(self.extras),
        }


def confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str],
) -> ConfusionMatrix:
    extras = [v for v in [*y_true, *y_pred] if v not in labels]
    label_tuple = tuple(dict.fromkeys([*labels, *extras]))
    matrix = {r: {c: 0 for c in label_tuple} for r in label_tuple}
    for t, p in zip(y_true, y_pred, strict=True):
        matrix[t][p] += 1
    return ConfusionMatrix(labels=label_tuple, matrix=matrix)


def _prf_from_counts(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    if precision + recall <= 0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    return precision, recall, f1


def classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    field: str,
    labels: Sequence[str],
    caveat: str | None = None,
) -> ClassificationMetrics:
    if len(y_true) != len(y_pred):
        raise ValueError(f"{field}: y_true and y_pred length mismatch")
    n = len(y_true)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    active_labels = [
        lab
        for lab in cm.labels
        if sum(cm.matrix[lab].values()) > 0 or any(cm.matrix[r][lab] > 0 for r in cm.labels)
    ]
    per_p: dict[str, float] = {}
    per_r: dict[str, float] = {}
    per_f: dict[str, float] = {}
    support: dict[str, int] = {}
    scored: list[tuple[float, float, float]] = []

    for lab in cm.labels:
        tp = cm.matrix[lab][lab]
        fp = sum(cm.matrix[r][lab] for r in cm.labels if r != lab)
        fn = sum(cm.matrix[lab][c] for c in cm.labels if c != lab)
        support[lab] = sum(cm.matrix[lab].values())
        p, r, f1 = _prf_from_counts(tp, fp, fn)
        per_p[lab] = p
        per_r[lab] = r
        per_f[lab] = f1
        if tp + fp + fn > 0:
            scored.append((p, r, f1))

    accuracy = (
        sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == p) / n if n else 0.0
    )
    if scored:
        macro_p = sum(x[0] for x in scored) / len(scored)
        macro_r = sum(x[1] for x in scored) / len(scored)
        macro_f = sum(x[2] for x in scored) / len(scored)
    else:
        macro_p = macro_r = macro_f = 0.0

    small_n = n < SMALL_N_THRESHOLD
    default_caveat = None
    if small_n:
        default_caveat = (
            f"n={n} is small; accuracy and per-class F1 are noisy calibration checks, "
            "not hidden-set performance."
        )
    return ClassificationMetrics(
        field=field,
        n_examples=n,
        accuracy=float(accuracy),
        macro_precision=float(macro_p),
        macro_recall=float(macro_r),
        macro_f1=float(macro_f),
        per_class_precision=per_p,
        per_class_recall=per_r,
        per_class_f1=per_f,
        support=support,
        confusion=cm.to_dict(),
        labels=cm.labels,
        small_n=small_n,
        caveat=caveat or default_caveat,
    )


def macro_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] = TONES,
) -> tuple[float, dict[str, float]]:
    metrics = classification_metrics(y_true, y_pred, field="legacy", labels=labels)
    return metrics.macro_f1, metrics.per_class_f1


def _normalize_noise_type(text: str) -> str:
    return " ".join(text.strip().lower().replace("_", " ").replace("-", " ").split())


def _token_jaccard(a: str, b: str) -> float:
    ta = set(_normalize_noise_type(a).split())
    tb = set(_normalize_noise_type(b).split())
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def evaluate_noise_type(
    expected: Sequence[PredictionResult],
    predicted: Sequence[PredictionResult],
) -> NoiseTypeMetrics:
    pairs = [
        (e.background_noise_type, p.background_noise_type)
        for e, p in zip(expected, predicted, strict=True)
        if e.background_noise_present and p.background_noise_present
        and e.background_noise_type
        and p.background_noise_type
    ]
    if not pairs:
        return NoiseTypeMetrics(
            n_both_present=0,
            exact_match_rate=None,
            normalized_match_rate=None,
            mean_token_jaccard=None,
        )
    exact = sum(1 for a, b in pairs if a == b) / len(pairs)
    norm = sum(1 for a, b in pairs if _normalize_noise_type(a) == _normalize_noise_type(b)) / len(
        pairs
    )
    jacc = sum(_token_jaccard(a, b) for a, b in pairs) / len(pairs)
    return NoiseTypeMetrics(
        n_both_present=len(pairs),
        exact_match_rate=float(exact),
        normalized_match_rate=float(norm),
        mean_token_jaccard=float(jacc),
    )


def evaluate_multifield(
    expected: Sequence[PredictionResult],
    predicted: Sequence[PredictionResult],
    *,
    split: str = "full_set",
    is_validation: bool = False,
    is_training_set_report: bool = False,
    n_groups: int = 0,
    disclaimer: str | None = None,
) -> MultiFieldEvaluation:
    if len(expected) != len(predicted):
        raise ValueError("expected and predicted must have the same length")

    n = len(expected)
    small_n = n < SMALL_N_THRESHOLD
    if is_training_set_report:
        default_disclaimer = (
            "TRAINING-SET REPORT — not validation. Do not treat these numbers as "
            "held-out or hidden-set performance."
        )
    elif is_validation:
        default_disclaimer = (
            "Held-out / grouped validation metrics. With small n, treat as noisy "
            "calibration checks — not hidden-set performance."
        )
    else:
        default_disclaimer = (
            "Labeled-set calibration check only. Not hidden-set performance. "
            "Do not report fit-on-all metrics as validation."
        )
    if small_n:
        default_disclaimer += f" n={n} is small; per-class estimates are unstable."

    tone_true = [e.emotional_tone.value for e in expected]
    tone_pred = [p.emotional_tone.value for p in predicted]
    tone_metrics = classification_metrics(
        tone_true, tone_pred, field="emotional_tone", labels=TONES
    )

    intensity = classification_metrics(
        [e.emotional_intensity.value for e in expected],
        [p.emotional_intensity.value for p in predicted],
        field="emotional_intensity",
        labels=INTENSITIES,
    )
    noise_present = classification_metrics(
        [str(e.background_noise_present).lower() for e in expected],
        [str(p.background_noise_present).lower() for p in predicted],
        field="background_noise_present",
        labels=BINARY_LABELS,
    )
    noise_sev = classification_metrics(
        [e.background_noise_severity.value for e in expected],
        [p.background_noise_severity.value for p in predicted],
        field="background_noise_severity",
        labels=NOISE_SEVERITIES,
    )
    quality = classification_metrics(
        [e.audio_quality.value for e in expected],
        [p.audio_quality.value for p in predicted],
        field="audio_quality",
        labels=QUALITIES,
    )
    overlap = classification_metrics(
        [str(e.speaker_overlap_present).lower() for e in expected],
        [str(p.speaker_overlap_present).lower() for p in predicted],
        field="speaker_overlap_present",
        labels=BINARY_LABELS,
    )
    silence = classification_metrics(
        [str(e.long_silence_present).lower() for e in expected],
        [str(p.long_silence_present).lower() for p in predicted],
        field="long_silence_present",
        labels=BINARY_LABELS,
    )
    noise_type = evaluate_noise_type(expected, predicted)

    confs = [float(p.confidence) for p in predicted]
    correct = [t == p for t, p in zip(tone_true, tone_pred, strict=True)]
    ok_conf = [c for c, flag in zip(confs, correct, strict=True) if flag]
    bad_conf = [c for c, flag in zip(confs, correct, strict=True) if not flag]

    return MultiFieldEvaluation(
        n_examples=n,
        n_groups=n_groups,
        split=split,
        is_validation=is_validation,
        is_training_set_report=is_training_set_report,
        small_n=small_n,
        disclaimer=disclaimer or default_disclaimer,
        emotional_tone=tone_metrics,
        emotional_intensity=intensity,
        background_noise_present=noise_present,
        background_noise_severity=noise_sev,
        audio_quality=quality,
        speaker_overlap_present=overlap,
        long_silence_present=silence,
        background_noise_type=noise_type,
        mean_confidence=float(sum(confs) / len(confs)) if confs else 0.0,
        confidence_when_tone_correct=float(sum(ok_conf) / len(ok_conf)) if ok_conf else 0.0,
        confidence_when_tone_incorrect=float(sum(bad_conf) / len(bad_conf)) if bad_conf else 0.0,
    )


def evaluate_tone_predictions(
    expected: Sequence[PredictionResult],
    predicted: Sequence[PredictionResult],
) -> EvaluationSummary:
    """Tone-only summary for calibrate_fusion and lightweight callers."""
    multi = evaluate_multifield(expected, predicted, split="full_set", is_validation=False)
    return EvaluationSummary(
        n_examples=multi.n_examples,
        accuracy=multi.emotional_tone.accuracy,
        macro_f1=multi.emotional_tone.macro_f1,
        per_class_f1=dict(multi.emotional_tone.per_class_f1),
        confusion=multi.emotional_tone.confusion,
        mean_confidence=multi.mean_confidence,
        confidence_when_correct=multi.confidence_when_tone_correct,
        confidence_when_incorrect=multi.confidence_when_tone_incorrect,
    )


def evaluate_predictions(
    expected: Iterable[PredictionResult],
    predicted: Iterable[PredictionResult],
) -> EvaluationSummary:
    """Public metrics entry used by calibration / offline eval (tone-focused)."""
    return evaluate_tone_predictions(list(expected), list(predicted))
