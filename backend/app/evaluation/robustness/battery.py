"""Run the hidden-set robustness battery and score metamorphic invariances."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from app.audio.ingest import load_audio_clip
from app.config.settings import Settings, get_settings
from app.domain.schema import PredictionResult
from app.evaluation.robustness.rules import (
    INVARIANCE_RULES,
    prediction_fingerprint,
    tone_stable,
)
from app.evaluation.robustness import transforms as T
from app.inference.orchestrator import build_baseline_v1_provider


@dataclass
class RobustnessCaseResult:
    case_id: str
    transform: str
    family: str
    path: str
    base_case_id: str | None
    prediction: dict[str, Any]
    wall_ms: float
    rule_ids: list[str] = field(default_factory=list)
    rule_failures: list[str] = field(default_factory=list)
    tone_stable_vs_base: bool | None = None
    notes: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RobustnessReport:
    generated_at: str
    provider: str
    n_cases: int
    n_passed: int
    n_failed: int
    n_errors: int
    stability: dict[str, Any]
    systematic_instabilities: list[str]
    cases: list[RobustnessCaseResult]
    disclaimer: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "provider": self.provider,
            "n_cases": self.n_cases,
            "n_passed": self.n_passed,
            "n_failed": self.n_failed,
            "n_errors": self.n_errors,
            "stability": self.stability,
            "systematic_instabilities": self.systematic_instabilities,
            "cases": [c.to_dict() for c in self.cases],
            "disclaimer": self.disclaimer,
            "trial_labels_used": False,
        }


def _predict(path: Path, *, settings: Settings, provider) -> tuple[PredictionResult, float]:
    started = perf_counter()
    clip = load_audio_clip(path, settings=settings)
    result, _ = provider.analyze(clip, include_evidence=False)
    return result, (perf_counter() - started) * 1000.0


def _apply_rules(
    *,
    rule_ids: list[str],
    variant: PredictionResult,
    base: PredictionResult | None,
) -> list[str]:
    failures: list[str] = []
    for rid in rule_ids:
        rule = INVARIANCE_RULES[rid]
        failures.extend(rule.check(variant, base, {}))
    return failures


def run_robustness_battery(
    *,
    out_dir: Path,
    settings: Settings | None = None,
    provider=None,
) -> RobustnessReport:
    """
    Generate controlled transforms of synthetic speech and score invariances.

    Does not use expected labels from the three trial files.
    """
    settings = settings or get_settings()
    settings.ensure_runtime_dirs()
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    provider = provider or build_baseline_v1_provider(settings)
    provider_name = getattr(provider, "name", "baseline_v1")

    base_wave = T.telephony_base(duration_s=4.0, sample_rate=16000)
    base_path = T.write_audio(audio_dir / "base_telephony.wav", base_wave)
    base_pred, base_ms = _predict(base_path, settings=settings, provider=provider)

    cases: list[RobustnessCaseResult] = []
    predictions: dict[str, PredictionResult] = {"base_telephony": base_pred}

    cases.append(
        RobustnessCaseResult(
            case_id="base_telephony",
            transform="identity",
            family="base",
            path=str(base_path),
            base_case_id=None,
            prediction=prediction_fingerprint(base_pred),
            wall_ms=round(base_ms, 3),
            notes=["Synthetic telephony-like speech; not a trial call."],
        )
    )

    # --- Volume ---
    for name, factor in (("lower_volume", 0.25), ("higher_volume_no_clip", 1.8)):
        wave = T.scale_volume(base_wave, factor)
        path = T.write_audio(audio_dir / f"{name}.wav", wave)
        pred, ms = _predict(path, settings=settings, provider=provider)
        predictions[name] = pred
        fails = _apply_rules(
            rule_ids=["volume_no_escalation"], variant=pred, base=base_pred
        )
        cases.append(
            RobustnessCaseResult(
                case_id=name,
                transform=name,
                family="volume",
                path=str(path),
                base_case_id="base_telephony",
                prediction=prediction_fingerprint(pred),
                wall_ms=round(ms, 3),
                rule_ids=["volume_no_escalation"],
                rule_failures=fails,
                tone_stable_vs_base=tone_stable(base_pred, pred),
            )
        )

    # --- Codec ---
    for codec in ("wav", "mp3", "ogg"):
        cid = f"codec_{codec}"
        path = audio_dir / f"{cid}.{codec if codec != 'wav' else 'wav'}"
        T.encode_with_codec(base_wave, path, codec=codec)
        pred, ms = _predict(path, settings=settings, provider=provider)
        predictions[cid] = pred
        fails = _apply_rules(rule_ids=["codec_no_noise"], variant=pred, base=base_pred)
        cases.append(
            RobustnessCaseResult(
                case_id=cid,
                transform=f"codec:{codec}",
                family="codec",
                path=str(path),
                base_case_id="base_telephony",
                prediction=prediction_fingerprint(pred),
                wall_ms=round(ms, 3),
                rule_ids=["codec_no_noise"],
                rule_failures=fails,
                tone_stable_vs_base=tone_stable(base_pred, pred),
            )
        )

    # --- Sample rates ---
    for sr in (8000, 16000, 44100):
        cid = f"sr_{sr}"
        wave = T.resample(base_wave, sr)
        path = T.write_audio(audio_dir / f"{cid}.wav", wave)
        pred, ms = _predict(path, settings=settings, provider=provider)
        predictions[cid] = pred
        fails = _apply_rules(
            rule_ids=["resample_tone_stability"], variant=pred, base=base_pred
        )
        cases.append(
            RobustnessCaseResult(
                case_id=cid,
                transform=f"resample:{sr}",
                family="sample_rate",
                path=str(path),
                base_case_id="base_telephony",
                prediction=prediction_fingerprint(pred),
                wall_ms=round(ms, 3),
                rule_ids=["resample_tone_stability"],
                rule_failures=fails,
                tone_stable_vs_base=tone_stable(base_pred, pred),
            )
        )

    # --- Channels ---
    for name, wave in (
        ("mono", T.Waveform(base_wave.mono(), base_wave.sample_rate)),
        ("stereo_duplicated", T.to_stereo_duplicated(base_wave)),
        ("stereo_independent", T.to_stereo_independent(base_wave)),
    ):
        path = T.write_audio(audio_dir / f"channel_{name}.wav", wave)
        pred, ms = _predict(path, settings=settings, provider=provider)
        predictions[f"channel_{name}"] = pred
        fails = _apply_rules(rule_ids=["channel_no_noise"], variant=pred, base=base_pred)
        cases.append(
            RobustnessCaseResult(
                case_id=f"channel_{name}",
                transform=f"channel:{name}",
                family="channel",
                path=str(path),
                base_case_id="base_telephony",
                prediction=prediction_fingerprint(pred),
                wall_ms=round(ms, 3),
                rule_ids=["channel_no_noise"],
                rule_failures=fails,
                tone_stable_vs_base=tone_stable(base_pred, pred),
            )
        )

    # --- Telephony band / clip / compression ---
    tel = T.telephone_band_limit(base_wave)
    path = T.write_audio(audio_dir / "telephone_band.wav", tel)
    pred, ms = _predict(path, settings=settings, provider=provider)
    fails = _apply_rules(rule_ids=["telephony_not_severe"], variant=pred, base=base_pred)
    cases.append(
        RobustnessCaseResult(
            case_id="telephone_band",
            transform="telephone_band_limit",
            family="bandwidth",
            path=str(path),
            base_case_id="base_telephony",
            prediction=prediction_fingerprint(pred),
            wall_ms=round(ms, 3),
            rule_ids=["telephony_not_severe"],
            rule_failures=fails,
            tone_stable_vs_base=tone_stable(base_pred, pred),
        )
    )

    clipped = T.mild_clip(base_wave)
    path = T.write_audio(audio_dir / "mild_clipping.wav", clipped)
    pred, ms = _predict(path, settings=settings, provider=provider)
    fails = _apply_rules(rule_ids=["mild_clip_no_noise"], variant=pred, base=base_pred)
    cases.append(
        RobustnessCaseResult(
            case_id="mild_clipping",
            transform="mild_clipping",
            family="quality",
            path=str(path),
            base_case_id="base_telephony",
            prediction=prediction_fingerprint(pred),
            wall_ms=round(ms, 3),
            rule_ids=["mild_clip_no_noise"],
            rule_failures=fails,
            tone_stable_vs_base=tone_stable(base_pred, pred),
        )
    )

    try:
        comp = T.compression_artifacts(base_wave, bitrate_k=24)
        path = T.write_audio(audio_dir / "compression_artifacts.wav", comp)
        pred, ms = _predict(path, settings=settings, provider=provider)
        fails = _apply_rules(
            rule_ids=["compression_no_distress"], variant=pred, base=base_pred
        )
        cases.append(
            RobustnessCaseResult(
                case_id="compression_artifacts",
                transform="low_bitrate_mp3_roundtrip",
                family="compression",
                path=str(path),
                base_case_id="base_telephony",
                prediction=prediction_fingerprint(pred),
                wall_ms=round(ms, 3),
                rule_ids=["compression_no_distress"],
                rule_failures=fails,
                tone_stable_vs_base=tone_stable(base_pred, pred),
            )
        )
    except Exception as exc:  # noqa: BLE001
        cases.append(
            RobustnessCaseResult(
                case_id="compression_artifacts",
                transform="low_bitrate_mp3_roundtrip",
                family="compression",
                path="",
                base_case_id="base_telephony",
                prediction={},
                wall_ms=0.0,
                error=str(exc),
            )
        )

    # --- Background noise beds ---
    for kind in ("office", "tv", "road", "wind", "static"):
        cid = f"noise_{kind}"
        # Levels chosen so the bed is audibly present — not tuned to trial labels.
        level = {
            "office": 0.28,
            "tv": 0.26,
            "road": 0.24,
            "wind": 0.30,
            "static": 0.40,
        }[kind]
        wave = T.add_noise_bed(base_wave, kind=kind, level=level)
        path = T.write_audio(audio_dir / f"{cid}.wav", wave)
        pred, ms = _predict(path, settings=settings, provider=provider)
        fails = _apply_rules(
            rule_ids=["noise_fields_not_auto_distress"], variant=pred, base=base_pred
        )
        cases.append(
            RobustnessCaseResult(
                case_id=cid,
                transform=f"add_noise:{kind}",
                family="noise",
                path=str(path),
                base_case_id="base_telephony",
                prediction=prediction_fingerprint(pred),
                wall_ms=round(ms, 3),
                rule_ids=["noise_fields_not_auto_distress"],
                rule_failures=fails,
                tone_stable_vs_base=tone_stable(base_pred, pred),
            )
        )

    # --- Dropouts / dead air / pauses ---
    drop = T.insert_dropouts(base_wave, dropout_ms=40.0, count=5)
    path = T.write_audio(audio_dir / "short_dropouts.wav", drop)
    pred, ms = _predict(path, settings=settings, provider=provider)
    fails = _apply_rules(rule_ids=["dropouts_no_distress"], variant=pred, base=base_pred)
    cases.append(
        RobustnessCaseResult(
            case_id="short_dropouts",
            transform="short_dropouts",
            family="continuity",
            path=str(path),
            base_case_id="base_telephony",
            prediction=prediction_fingerprint(pred),
            wall_ms=round(ms, 3),
            rule_ids=["dropouts_no_distress"],
            rule_failures=fails,
            tone_stable_vs_base=tone_stable(base_pred, pred),
        )
    )

    dead = T.insert_dead_air(base_wave, dead_seconds=5.0)
    path = T.write_audio(audio_dir / "long_dead_air.wav", dead)
    pred, ms = _predict(path, settings=settings, provider=provider)
    fails = _apply_rules(
        rule_ids=["dead_air_silence_not_distress"], variant=pred, base=None
    )
    cases.append(
        RobustnessCaseResult(
            case_id="long_dead_air",
            transform="long_dead_air",
            family="silence",
            path=str(path),
            base_case_id="base_telephony",
            prediction=prediction_fingerprint(pred),
            wall_ms=round(ms, 3),
            rule_ids=["dead_air_silence_not_distress"],
            rule_failures=fails,
        )
    )

    pauses = T.conversational_pause_variant(duration_s=7.0, pause_s=1.4)
    path = T.write_audio(audio_dir / "conversational_pauses.wav", pauses)
    pred, ms = _predict(path, settings=settings, provider=provider)
    fails = _apply_rules(rule_ids=["pauses_not_long_silence"], variant=pred, base=None)
    cases.append(
        RobustnessCaseResult(
            case_id="conversational_pauses",
            transform="conversational_pauses",
            family="silence",
            path=str(path),
            base_case_id=None,
            prediction=prediction_fingerprint(pred),
            wall_ms=round(ms, 3),
            rule_ids=["pauses_not_long_silence"],
            rule_failures=fails,
        )
    )

    # --- Overlap ---
    overlap = T.speaker_overlap_variant(duration_s=3.5)
    path = T.write_audio(audio_dir / "speaker_overlap.wav", overlap)
    pred, ms = _predict(path, settings=settings, provider=provider)
    fails = _apply_rules(rule_ids=["overlap_detected"], variant=pred, base=None)
    cases.append(
        RobustnessCaseResult(
            case_id="speaker_overlap",
            transform="speaker_overlap",
            family="overlap",
            path=str(path),
            base_case_id=None,
            prediction=prediction_fingerprint(pred),
            wall_ms=round(ms, 3),
            rule_ids=["overlap_detected"],
            rule_failures=fails,
            notes=["Soft preference: miss is recorded as a rule failure for visibility."],
        )
    )

    # --- Boundary burst ---
    quiet_base = T.speech_like_base(duration_s=6.0)
    quiet_path = T.write_audio(audio_dir / "boundary_base.wav", quiet_base)
    quiet_pred, quiet_ms = _predict(quiet_path, settings=settings, provider=provider)
    cases.append(
        RobustnessCaseResult(
            case_id="boundary_base",
            transform="identity",
            family="segmentation",
            path=str(quiet_path),
            base_case_id=None,
            prediction=prediction_fingerprint(quiet_pred),
            wall_ms=round(quiet_ms, 3),
        )
    )
    burst = T.emotional_burst_near_boundary(duration_s=6.0, segment_hint_s=3.0)
    path = T.write_audio(audio_dir / "emotional_burst_near_boundary.wav", burst)
    pred, ms = _predict(path, settings=settings, provider=provider)
    fails = _apply_rules(
        rule_ids=["boundary_burst_no_distress"], variant=pred, base=quiet_pred
    )
    cases.append(
        RobustnessCaseResult(
            case_id="emotional_burst_near_boundary",
            transform="emotional_burst_near_boundary",
            family="segmentation",
            path=str(path),
            base_case_id="boundary_base",
            prediction=prediction_fingerprint(pred),
            wall_ms=round(ms, 3),
            rule_ids=["boundary_burst_no_distress"],
            rule_failures=fails,
            tone_stable_vs_base=tone_stable(quiet_pred, pred),
            notes=[
                "Burst may change intensity; inventing distressed from a non-escalated "
                "base is a failure."
            ],
        )
    )

    # Stability summary across content-preserving transforms
    content_preserving = [
        c
        for c in cases
        if c.family in {"volume", "codec", "sample_rate", "channel", "bandwidth", "compression"}
        and c.error is None
        and c.tone_stable_vs_base is not None
    ]
    stable_count = sum(1 for c in content_preserving if c.tone_stable_vs_base)
    stability = {
        "content_preserving_cases": len(content_preserving),
        "tone_stable_vs_base": stable_count,
        "tone_stability_rate": (
            round(stable_count / len(content_preserving), 4) if content_preserving else None
        ),
        "base_tone": prediction_fingerprint(base_pred)["emotional_tone"],
        "base_intensity": prediction_fingerprint(base_pred)["emotional_intensity"],
    }

    n_errors = sum(1 for c in cases if c.error)
    scored = [c for c in cases if c.rule_ids and c.error is None]
    n_failed = sum(1 for c in scored if c.rule_failures)
    n_passed = len(scored) - n_failed

    # Systematic instability: family-level repeated failures
    systematic: list[str] = []
    by_family: dict[str, list[RobustnessCaseResult]] = {}
    for c in cases:
        by_family.setdefault(c.family, []).append(c)
    for family, rows in by_family.items():
        failed_rows = [r for r in rows if r.rule_failures]
        if len(failed_rows) >= 2:
            systematic.append(
                f"Family `{family}`: {len(failed_rows)}/{len(rows)} cases failed "
                f"invariance checks ({', '.join(sorted({f for r in failed_rows for f in r.rule_failures}))})."
            )
    # Tone flips under volume/codec alone
    for c in cases:
        if c.family in {"volume", "codec"} and c.tone_stable_vs_base is False:
            systematic.append(
                f"Tone unstable under `{c.transform}` "
                f"(base={stability['base_tone']} → {c.prediction.get('emotional_tone')})."
            )

    # Soft secondary observations (not hard rule failures)
    soft_notes: list[str] = []
    for c in cases:
        if c.error or not c.prediction:
            continue
        if c.case_id == "long_dead_air":
            if c.prediction.get("background_noise_present"):
                soft_notes.append(
                    "long_dead_air also set background_noise_present=true "
                    "(secondary coupling; primary silence/distress rules still hold)."
                )
            if c.prediction.get("speaker_overlap_present"):
                soft_notes.append(
                    "long_dead_air also set speaker_overlap_present=true "
                    "(secondary coupling; investigate if discontinuity artifacts)."
                )
        if c.case_id == "speaker_overlap" and c.prediction.get("background_noise_present"):
            soft_notes.append(
                "speaker_overlap also set background_noise_present=true "
                "(overlap bed may look like noise; not forced identical)."
            )
        if c.case_id == "mild_clipping" and c.prediction.get("audio_quality") == "clear":
            soft_notes.append(
                "mild_clipping remained audio_quality=clear "
                "(detector may require stronger clipping before impairment)."
            )

    report = RobustnessReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        provider=str(provider_name),
        n_cases=len(cases),
        n_passed=n_passed,
        n_failed=n_failed,
        n_errors=n_errors,
        stability=stability,
        systematic_instabilities=sorted(set(systematic)),
        cases=cases,
        disclaimer=(
            "Metamorphic / invariance battery on synthetic transforms. "
            "Does not use expected labels from the three trial files. "
            "Not hidden-set accuracy. Exact emotional labels are intentionally unknown."
        ),
    )
    # Attach soft notes onto report via stability extras for JSON consumers
    report.stability["soft_observations"] = sorted(set(soft_notes))
    return report


def write_robustness_artifacts(report: RobustnessReport, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    report_path = out_dir / "report.md"
    results_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    report_path.write_text(_markdown(report), encoding="utf-8")
    return {"results_json": results_path, "report_md": report_path}


def _markdown(report: RobustnessReport) -> str:
    lines = [
        "# Hidden-set robustness battery",
        "",
        f"Generated: `{report.generated_at}`",
        f"Provider: `{report.provider}`",
        "",
        report.disclaimer,
        "",
        "## Summary",
        "",
        f"- Cases: **{report.n_cases}**",
        f"- Invariance checks passed: **{report.n_passed}**",
        f"- Invariance checks failed: **{report.n_failed}**",
        f"- Runtime errors: **{report.n_errors}**",
        f"- Tone stability (content-preserving transforms): "
        f"**{report.stability.get('tone_stable_vs_base')}** / "
        f"**{report.stability.get('content_preserving_cases')}** "
        f"(rate={report.stability.get('tone_stability_rate')})",
        f"- Base tone/intensity: "
        f"`{report.stability.get('base_tone')}` / `{report.stability.get('base_intensity')}`",
        "",
        "## Systematic instabilities",
        "",
    ]
    if report.systematic_instabilities:
        for item in report.systematic_instabilities:
            lines.append(f"- {item}")
    else:
        lines.append("- None detected at family level for hard invariance rules.")
    soft = report.stability.get("soft_observations") or []
    lines.extend(["", "## Soft observations (not hard failures)", ""])
    if soft:
        for item in soft:
            lines.append(f"- {item}")
    else:
        lines.append("- None.")
    lines.extend(["", "## Cases", ""])
    lines.append(
        "| Case | Family | Tone | Intensity | Noise | Quality | Overlap | Silence | Conf | Rules | Failures |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---:|---|---|")
    for c in report.cases:
        if c.error:
            lines.append(
                f"| `{c.case_id}` | {c.family} | ERROR | — | — | — | — | — | — | — | `{c.error}` |"
            )
            continue
        p = c.prediction
        fails = "; ".join(c.rule_failures) if c.rule_failures else ""
        lines.append(
            "| `{id}` | {fam} | {tone} | {inten} | {noise} | {qual} | {ov} | {sil} | {conf:.3f} | {rules} | {fails} |".format(
                id=c.case_id,
                fam=c.family,
                tone=p.get("emotional_tone"),
                inten=p.get("emotional_intensity"),
                noise=p.get("background_noise_present"),
                qual=p.get("audio_quality"),
                ov=p.get("speaker_overlap_present"),
                sil=p.get("long_silence_present"),
                conf=float(p.get("confidence") or 0.0),
                rules=",".join(c.rule_ids) or "—",
                fails=fails or "—",
            )
        )
    lines.extend(
        [
            "",
            "## Invariance rules tested",
            "",
        ]
    )
    for rule in INVARIANCE_RULES.values():
        lines.append(f"- `{rule.rule_id}`: {rule.description}")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Transforms are synthetic and controlled; exact emotional ground truth is unknown.",
            "- Failures indicate broken invariances or detector gaps — not label accuracy.",
            "- Do not retune thresholds to force every synthetic transform identical.",
            "",
            "## Stop",
            "",
        ]
    )
    return "\n".join(lines) + "\n"
