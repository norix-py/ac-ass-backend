"""Probabilistic emotion fusion with customer-focused evidence and taxonomy gates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from app.domain.internals import EmotionPartial
from app.domain.schema import AudioQuality, EmotionalIntensity, EmotionalTone
from app.inference.evidence import InternalEvidence
from app.inference.fusion.aggregation import EmotionSegment, aggregate_emotion_segments
from app.inference.fusion.config import CalibrationConfig
from app.inference.fusion.distributions import (
    add_mass,
    apply_temperature,
    argmax_tone,
    entropy,
    mean_pairwise_disagreement,
    mix_weighted,
    normalize,
    non_neutral_mass,
    peak_mass,
    positive_mass,
    scale_tone,
    top_label_agreement,
    top_two_margin,
)


ESCALATION_TONES = (
    EmotionalTone.UPSET.value,
    EmotionalTone.DISTRESSED.value,
    EmotionalTone.FRUSTRATED.value,
)


@dataclass(frozen=True)
class ProviderVote:
    name: str
    distribution: dict[str, float]
    reliability: float
    available: bool
    failed: bool = False


@dataclass(frozen=True)
class EmotionFusionTrace:
    votes: list[ProviderVote]
    mixed: dict[str, float]
    gated: dict[str, float]
    decision_scores: dict[str, float]
    disagreement: float
    agreement: float
    entropy: float
    failures: int
    sources_used: list[str]
    escalation: float = 0.0
    intensity_score: float = 0.0


def _audio_quality_reliability(evidence: InternalEvidence, config: CalibrationConfig) -> float:
    q = None
    ne = evidence.non_emotion if isinstance(evidence.non_emotion, dict) else {}
    qev = ne.get("quality") if isinstance(ne, dict) else None
    if isinstance(qev, dict) and qev.get("audio_quality"):
        q = str(qev.get("audio_quality"))
    if q == AudioQuality.SEVERELY_IMPAIRED.value:
        return config.quality_reliability_severe
    if q == AudioQuality.SLIGHTLY_IMPAIRED.value:
        return config.quality_reliability_slight
    return 1.0


def _role_reliability(speaker: Mapping[str, Any], config: CalibrationConfig) -> float:
    roles = speaker.get("roles") if isinstance(speaker, dict) else None
    if not isinstance(roles, dict):
        return 1.0
    if roles.get("uncertain"):
        return config.role_uncertain_reliability
    conf = float(roles.get("role_confidence") or 0.0)
    return max(config.role_uncertain_reliability, min(1.0, 0.55 + 0.45 * conf))


def _escalation_from_probs(probs: Mapping[str, float]) -> float:
    return float(
        probs.get(EmotionalTone.UPSET.value, 0.0)
        + probs.get(EmotionalTone.DISTRESSED.value, 0.0)
        + 0.5 * probs.get(EmotionalTone.FRUSTRATED.value, 0.0)
    )


def segment_escalation_score(evidence: InternalEvidence, config: CalibrationConfig) -> float:
    """
    Short strong escalations matter; single noisy frames do not dominate.
    Uses customer SER windows when available, else all SER segments.
    """
    speaker = evidence.speaker_analysis if isinstance(evidence.speaker_analysis, dict) else {}
    ser = evidence.acoustic_ser if isinstance(evidence.acoustic_ser, dict) else {}
    rows: list[Mapping[str, Any]] = []
    cust = speaker.get("customer_acoustic_ser") if isinstance(speaker, dict) else None
    # Prefer timed SER segments filtered earlier; fall back to all SER segments.
    if isinstance(ser, dict) and isinstance(ser.get("segments"), list):
        rows = [s for s in ser["segments"] if isinstance(s, dict)]
    if not rows and isinstance(cust, dict) and cust.get("probabilities"):
        return min(1.0, _escalation_from_probs(cust["probabilities"]))

    scored: list[tuple[float, float]] = []
    for s in rows:
        probs = s.get("probabilities") or {}
        if not isinstance(probs, Mapping):
            continue
        esc = _escalation_from_probs(probs)
        dur = max(
            config.segment_min_seconds * 0.5,
            float(s.get("end_seconds", 0.0)) - float(s.get("start_seconds", 0.0)),
        )
        if esc < config.segment_escalation_threshold:
            continue
        w = (dur ** config.segment_duration_power) * (
            1.0 + config.segment_escalation_boost * (esc - config.segment_escalation_threshold)
        )
        scored.append((w, esc))
    if not scored:
        # Customer aggregated emotion as weak escalation proxy
        cust_emo = speaker.get("customer_emotion") if isinstance(speaker, dict) else None
        if isinstance(cust_emo, dict) and cust_emo.get("probabilities"):
            return min(1.0, 0.85 * _escalation_from_probs(cust_emo["probabilities"]))
        return 0.0
    # Cap any single segment's contribution
    total_w = sum(w for w, _ in scored) + 1e-12
    cap = config.segment_max_weight_fraction * total_w
    mix = 0.0
    for w, esc in scored:
        mix += min(w, cap) * esc
    return float(min(1.0, mix / max(total_w, 1e-12)))


def collect_provider_votes(
    *,
    prosody: EmotionPartial | None,
    evidence: InternalEvidence,
    config: CalibrationConfig,
) -> list[ProviderVote]:
    """
    Build votes from customer-focused linguistic, acoustic SER, and prosody evidence.

    Absolute loudness is never used as a negative-emotion classifier.
    """
    votes: list[ProviderVote] = []
    weights = config.weights.normalized()
    speaker = evidence.speaker_analysis if isinstance(evidence.speaker_analysis, dict) else {}
    customer_emotion = speaker.get("customer_emotion") if speaker else None
    customer_available = bool(
        isinstance(customer_emotion, dict) and customer_emotion.get("available")
    )
    q_rel = _audio_quality_reliability(evidence, config)
    role_rel = _role_reliability(speaker, config)

    # --- Linguistic / semantic (customer transcript preferred) ---
    ling = evidence.linguistic_emotion or {}
    ling_probs = ling.get("probabilities") if isinstance(ling, dict) else None
    cust_ling = speaker.get("customer_linguistic") if isinstance(speaker, dict) else None
    customer_text = ""
    if isinstance(cust_ling, dict):
        customer_text = str(cust_ling.get("text") or "").strip()
        if cust_ling.get("probabilities"):
            ling_probs = cust_ling.get("probabilities")
    ling_failed = False
    has_text = bool(customer_text) or bool((evidence.transcript_text or "").strip())
    ling_available = bool(ling_probs) and has_text
    # Soft-dampen linguistic when it is neutral-dominant but SER escalates strongly.
    # Absolute loudness is never used; this is provider-agreement logic only.
    if ling_available and isinstance(ling_probs, Mapping):
        peak = peak_mass(ling_probs)
        rel = config.linguistic_reliability * max(0.15, peak) * weights.linguistic
        rel *= q_rel * role_rel
        if not has_text:
            ling_failed = True
            rel *= 0.25
        elif not customer_text:
            # Whole-call transcript without customer filter → softer weight
            rel *= 0.75
        ser_peek = None
        cust_ser = speaker.get("customer_acoustic_ser") if isinstance(speaker, dict) else None
        if isinstance(cust_ser, dict) and cust_ser.get("probabilities"):
            ser_peek = cust_ser.get("probabilities")
        elif isinstance(evidence.acoustic_ser, dict):
            ser_peek = evidence.acoustic_ser.get("aggregated_probabilities")
        if isinstance(ser_peek, Mapping):
            ser_esc = _escalation_from_probs(ser_peek)
            ling_top = argmax_tone(ling_probs)
            if (
                ling_top == EmotionalTone.NEUTRAL.value
                and ser_esc >= config.strong_provider_peak
                and peak_mass(ser_peek) >= config.strong_provider_peak
            ):
                rel *= 0.55
        votes.append(
            ProviderVote(
                name="linguistic",
                distribution=normalize(ling_probs),
                reliability=rel,
                available=True,
                failed=ling_failed,
            )
        )
    else:
        votes.append(
            ProviderVote(
                name="linguistic",
                distribution=normalize({EmotionalTone.NEUTRAL.value: 1.0}),
                reliability=config.missing_source_reliability,
                available=False,
                failed=False,
            )
        )

    # --- Acoustic SER (customer-overlapping aggregation preferred) ---
    ser = evidence.acoustic_ser or {}
    ser_probs = ser.get("aggregated_probabilities") if isinstance(ser, dict) else None
    cust_ser = speaker.get("customer_acoustic_ser") if isinstance(speaker, dict) else None
    if isinstance(cust_ser, dict) and cust_ser.get("probabilities"):
        ser_probs = cust_ser.get("probabilities")
    ser_fallback = bool(ser.get("fallback")) if isinstance(ser, dict) else False
    if (not ser_probs) and isinstance(ser, dict) and ser.get("segments"):
        segs = [
            EmotionSegment(
                start_seconds=float(s.get("start_seconds", 0.0)),
                end_seconds=float(s.get("end_seconds", 0.0)),
                probabilities=s.get("probabilities") or {},
                score=float(s.get("score") or 0.0),
                uncertainty=float(s.get("uncertainty") or 0.0),
            )
            for s in ser["segments"]
            if isinstance(s, dict)
        ]
        agg = aggregate_emotion_segments(segs, config=config)
        ser_probs = agg.probabilities
    ser_available = bool(ser_probs) and not ser_fallback
    if ser_available and isinstance(ser_probs, Mapping):
        conf = float(ser.get("provider_confidence") or peak_mass(ser_probs))
        if isinstance(cust_ser, dict) and cust_ser.get("provider_confidence") is not None:
            conf = float(cust_ser.get("provider_confidence") or conf)
        rel = config.acoustic_ser_reliability * max(0.15, conf) * weights.acoustic_ser
        rel *= q_rel * role_rel
        if isinstance(cust_ser, dict) and cust_ser.get("probabilities"):
            rel *= 1.12  # customer-filtered SER is more relevant
        votes.append(
            ProviderVote(
                name="acoustic_ser",
                distribution=normalize(ser_probs),
                reliability=rel,
                available=True,
                failed=False,
            )
        )
    else:
        votes.append(
            ProviderVote(
                name="acoustic_ser",
                distribution=normalize({EmotionalTone.NEUTRAL.value: 1.0}),
                reliability=config.missing_source_reliability,
                available=False,
                failed=ser_fallback,
            )
        )

    # --- Prosody (customer-aggregated; never absolute loudness) ---
    prosody_dist = None
    prosody_conf = None
    if customer_available and isinstance(customer_emotion, dict):
        cust_probs = customer_emotion.get("probabilities")
        if isinstance(cust_probs, Mapping) and cust_probs:
            prosody_dist = normalize(cust_probs)
            prosody_conf = float(peak_mass(prosody_dist))
    if prosody_dist is None and prosody is not None and prosody.distribution:
        prosody_dist = normalize(prosody.distribution)
        prosody_conf = float(prosody.confidence or peak_mass(prosody.distribution))

    if prosody_dist is not None:
        conf = float(prosody_conf or peak_mass(prosody_dist))
        rel = config.prosody_reliability * max(0.15, conf) * weights.prosody
        rel *= q_rel * role_rel
        if customer_available:
            rel *= 1.1
        votes.append(
            ProviderVote(
                name="prosody",
                distribution=prosody_dist,
                reliability=rel,
                available=True,
                failed=False,
            )
        )
    else:
        votes.append(
            ProviderVote(
                name="prosody",
                distribution=normalize({EmotionalTone.NEUTRAL.value: 1.0}),
                reliability=config.missing_source_reliability,
                available=False,
                failed=False,
            )
        )

    return votes


def fuse_emotion_votes(
    votes: list[ProviderVote],
    *,
    config: CalibrationConfig,
    prosody_activation: float = 0.0,
    escalation: float = 0.0,
) -> tuple[EmotionPartial, EmotionFusionTrace]:
    """
    Structured emotion fusion:

    1. Reliability-weighted mixture of available provider distributions
    2. Soft taxonomy gates (satisfied needs positive evidence; distressed needs stronger mass)
    3. Neutral only when evidence is weak — do not erase a strong single-provider peak
    4. Intensity from persistence/escalation/agreement (not tone-identity uncertainty alone)
    """
    available = [v for v in votes if v.available and v.reliability > 0]
    mixed = mix_weighted([(v.distribution, v.reliability) for v in available])
    mixed = apply_temperature(mixed, config.temperature)

    dists = [v.distribution for v in available]
    disagreement = mean_pairwise_disagreement(dists)
    agreement = top_label_agreement(dists)
    h = entropy(mixed)
    failures = sum(1 for v in votes if v.failed)

    gated = _apply_soft_gates(
        mixed,
        votes=available,
        config=config,
        disagreement=disagreement,
        agreement=agreement,
        entropy_value=h,
    )

    decision_scores = _decision_scores(
        gated,
        votes=available,
        config=config,
        agreement=agreement,
    )
    tone_value = argmax_tone(decision_scores)
    tone = EmotionalTone(tone_value)

    intensity, intensity_score = estimate_intensity(
        mixed=mixed,
        gated=gated,
        votes=available,
        prosody_activation=prosody_activation,
        escalation=escalation,
        agreement=agreement,
        config=config,
    )

    emotion_conf = float(
        max(
            0.1,
            min(
                0.9,
                0.40 * peak_mass(gated)
                + 0.30 * agreement
                + 0.30 * (1.0 - disagreement)
                - 0.12 * (1 if failures else 0),
            ),
        )
    )
    if len(available) <= 1:
        emotion_conf = min(emotion_conf, config.prosody_only_confidence_cap)

    partial = EmotionPartial(
        tone=tone,
        intensity=intensity,
        distribution=gated,
        confidence=emotion_conf,
    )
    trace = EmotionFusionTrace(
        votes=votes,
        mixed=mixed,
        gated=gated,
        decision_scores=decision_scores,
        disagreement=disagreement,
        agreement=agreement,
        entropy=h,
        failures=failures,
        sources_used=[v.name for v in available],
        escalation=float(escalation),
        intensity_score=float(intensity_score),
    )
    return partial, trace


def _provider_peak(votes: list[ProviderVote], tone: str) -> float:
    return max((v.distribution.get(tone, 0.0) for v in votes), default=0.0)


def _apply_soft_gates(
    mixed: Mapping[str, float],
    *,
    votes: list[ProviderVote],
    config: CalibrationConfig,
    disagreement: float,
    agreement: float,
    entropy_value: float,
) -> dict[str, float]:
    p = normalize(mixed)

    # Satisfied: require positive evidence, not residual "not negative".
    # Prefer semantic positive cues; weak SER "happy" alone should not flip a
    # clearly neutral linguistic read.
    positive_support = 0.0
    linguistic_positive = 0.0
    for v in votes:
        pos = positive_mass(v.distribution)
        positive_support = max(positive_support, pos)
        if v.name == "linguistic":
            linguistic_positive = pos
            if argmax_tone(v.distribution) == EmotionalTone.SATISFIED.value:
                linguistic_positive = max(linguistic_positive, peak_mass(v.distribution))
        if argmax_tone(v.distribution) == EmotionalTone.SATISFIED.value:
            positive_support = max(positive_support, peak_mass(v.distribution))
    if linguistic_positive < config.satisfied_min_mass * 0.45 and positive_support < config.satisfied_min_mass:
        p = scale_tone(p, EmotionalTone.SATISFIED.value, 0.2)
    elif positive_support < config.satisfied_min_mass * 0.5:
        p = scale_tone(p, EmotionalTone.SATISFIED.value, 0.25)
    elif positive_support < config.satisfied_min_mass:
        p = scale_tone(p, EmotionalTone.SATISFIED.value, 0.6)

    # Distressed: stronger bar than frustrated/upset.
    distressed_support = _provider_peak(votes, EmotionalTone.DISTRESSED.value)
    distressed_gate = 1.0
    if agreement < config.distressed_min_provider_agreement:
        distressed_gate *= 0.55
    if distressed_support < config.distressed_min_mass:
        distressed_gate *= max(0.25, distressed_support / max(config.distressed_min_mass, 1e-6))
    p = scale_tone(p, EmotionalTone.DISTRESSED.value, distressed_gate)

    # Strong single-provider escalation peaks (e.g. SER upset) must survive mild
    # linguistic/prosody disagreement — do not fabricate neutral certainty.
    strong_upset = _provider_peak(votes, EmotionalTone.UPSET.value)
    strong_frust = _provider_peak(votes, EmotionalTone.FRUSTRATED.value)
    strong_sat = _provider_peak(votes, EmotionalTone.SATISFIED.value)
    strong_peak = max(strong_upset, strong_frust, distressed_support, strong_sat)
    allow_neutral_boost = True
    if strong_peak >= config.strong_provider_peak and disagreement < 0.85:
        allow_neutral_boost = False
        # Dampen residual neutral mass when a provider has a clear non-neutral peak.
        p = scale_tone(p, EmotionalTone.NEUTRAL.value, 0.55)
        if strong_upset >= config.strong_provider_peak:
            p = add_mass(p, EmotionalTone.UPSET.value, 0.18 * strong_upset)
        elif strong_frust >= config.strong_provider_peak:
            p = add_mass(p, EmotionalTone.FRUSTRATED.value, 0.14 * strong_frust)
        elif strong_sat >= config.strong_provider_peak:
            p = add_mass(p, EmotionalTone.SATISFIED.value, 0.14 * strong_sat)

    if allow_neutral_boost and (
        entropy_value >= config.neutral_entropy_threshold
        or disagreement >= config.neutral_disagreement_threshold
    ):
        boost = (
            0.08
            + 0.12 * disagreement
            + 0.08 * max(0.0, entropy_value - config.neutral_entropy_threshold)
        )
        p = add_mass(p, EmotionalTone.NEUTRAL.value, boost)

    return normalize(p)


def _decision_scores(
    gated: Mapping[str, float],
    *,
    votes: list[ProviderVote],
    config: CalibrationConfig,
    agreement: float,
) -> dict[str, float]:
    """Taxonomy-aware decision scores: neutral / satisfied / frustrated / upset / distressed."""
    p = normalize(gated)
    scores = dict(p)

    floors = {
        EmotionalTone.SATISFIED.value: config.satisfied_min_mass,
        EmotionalTone.FRUSTRATED.value: config.frustrated_min_mass,
        EmotionalTone.UPSET.value: config.upset_min_mass,
        EmotionalTone.DISTRESSED.value: config.distressed_min_mass,
    }
    # Soft floors — skip floor crush when a provider already peaks on that tone.
    for tone, floor in floors.items():
        if scores[tone] < floor and _provider_peak(votes, tone) < config.strong_provider_peak:
            scores[tone] *= scores[tone] / max(floor, 1e-6)

    # Distressed must beat frustrated by margin unless provider peak is strong.
    if (
        scores[EmotionalTone.DISTRESSED.value]
        < scores[EmotionalTone.FRUSTRATED.value] + config.distressed_vs_frustrated_margin
        and _provider_peak(votes, EmotionalTone.DISTRESSED.value) < config.strong_provider_peak
    ):
        scores[EmotionalTone.DISTRESSED.value] *= 0.7

    # Upset vs frustrated: prefer upset only with stronger mass/peak.
    if _provider_peak(votes, EmotionalTone.UPSET.value) >= config.strong_provider_peak:
        peak = _provider_peak(votes, EmotionalTone.UPSET.value)
        scores[EmotionalTone.UPSET.value] = max(
            scores[EmotionalTone.UPSET.value],
            0.40 * scores[EmotionalTone.UPSET.value] + 0.60 * peak,
        )
        scores[EmotionalTone.NEUTRAL.value] *= 0.75

    sat = scores[EmotionalTone.SATISFIED.value]
    competitor = max(
        scores[EmotionalTone.NEUTRAL.value],
        scores[EmotionalTone.FRUSTRATED.value],
        scores[EmotionalTone.UPSET.value],
        scores[EmotionalTone.DISTRESSED.value],
    )
    if sat < competitor + config.satisfied_positive_margin:
        scores[EmotionalTone.SATISFIED.value] *= 0.75
    # Satisfied needs a real provider peak — do not promote from diffuse residual mass.
    if (
        _provider_peak(votes, EmotionalTone.SATISFIED.value) < config.strong_provider_peak
        and max(
            (
                positive_mass(v.distribution)
                for v in votes
                if v.name == "linguistic" and v.available
            ),
            default=0.0,
        )
        < config.satisfied_min_mass
    ):
        scores[EmotionalTone.SATISFIED.value] *= 0.55
    if _provider_peak(votes, EmotionalTone.SATISFIED.value) >= config.strong_provider_peak:
        peak = _provider_peak(votes, EmotionalTone.SATISFIED.value)
        scores[EmotionalTone.SATISFIED.value] = max(
            scores[EmotionalTone.SATISFIED.value],
            0.45 * scores[EmotionalTone.SATISFIED.value] + 0.55 * peak,
        )

    if (
        top_two_margin(scores) < config.neutral_margin
        and agreement < 0.55
        and _provider_peak(votes, EmotionalTone.UPSET.value) < config.strong_provider_peak
        and _provider_peak(votes, EmotionalTone.SATISFIED.value) < config.strong_provider_peak
    ):
        scores[EmotionalTone.NEUTRAL.value] += config.neutral_margin

    return normalize(scores)


def estimate_intensity(
    *,
    mixed: Mapping[str, float],
    gated: Mapping[str, float],
    votes: list[ProviderVote],
    prosody_activation: float,
    escalation: float,
    agreement: float,
    config: CalibrationConfig,
) -> tuple[EmotionalIntensity, float]:
    """
    Intensity from duration/escalation/agreement — not from tone-label uncertainty alone.

    Never uses absolute loudness. High requires strong evidence.
    """
    nn_mixed = non_neutral_mass(mixed)
    nn_gated = non_neutral_mass(gated)
    nn = max(nn_mixed, nn_gated)
    act = max(0.0, min(1.0, prosody_activation))
    esc = max(0.0, min(1.0, escalation))
    agree = max(0.0, min(1.0, agreement))
    # Provider peak escalation (customer SER/text) supports intensity even if gated softens tone
    peak_esc = max((_escalation_from_probs(v.distribution) for v in votes), default=0.0)

    score = (
        config.intensity_nn_weight * nn
        + config.intensity_prosody_blend * act
        + config.intensity_escalation_weight * max(esc, 0.85 * peak_esc)
        + config.intensity_agreement_weight * agree
    )
    score = float(max(0.0, min(1.0, score)))

    if score >= config.intensity_high_non_neutral_mass and (
        nn_mixed >= config.intensity_high_nn_floor
        or esc >= config.intensity_high_escalation_floor
        or peak_esc >= config.intensity_high_escalation_floor
    ):
        return EmotionalIntensity.HIGH, score
    if score >= config.intensity_medium_non_neutral_mass or nn_mixed >= 0.30 or esc >= 0.30:
        return EmotionalIntensity.MEDIUM, score
    return EmotionalIntensity.LOW, score


def fuse_emotion(
    *,
    prosody: EmotionPartial | None,
    evidence: InternalEvidence,
    config: CalibrationConfig | None = None,
) -> tuple[EmotionPartial, EmotionFusionTrace]:
    cfg = config or CalibrationConfig()
    votes = collect_provider_votes(prosody=prosody, evidence=evidence, config=cfg)
    activation = float(evidence.component_scores.get("emotion_activation", 0.0))
    # Prefer customer-relative activation when present
    cust = (
        evidence.speaker_analysis.get("customer_emotion")
        if isinstance(evidence.speaker_analysis, dict)
        else None
    )
    if isinstance(cust, dict) and cust.get("available"):
        # Map customer intensity bucket to a soft activation prior (not loudness)
        inten = str(cust.get("intensity") or "low")
        activation = max(
            activation,
            {"low": 0.25, "medium": 0.55, "high": 0.8}.get(inten, activation),
        )
    escalation = segment_escalation_score(evidence, cfg)
    return fuse_emotion_votes(
        votes,
        config=cfg,
        prosody_activation=activation,
        escalation=escalation,
    )


def trace_to_debug(trace: EmotionFusionTrace) -> dict[str, Any]:
    return {
        "sources_used": trace.sources_used,
        "disagreement": trace.disagreement,
        "agreement": trace.agreement,
        "entropy": trace.entropy,
        "failures": trace.failures,
        "escalation": trace.escalation,
        "intensity_score": trace.intensity_score,
        "mixed": trace.mixed,
        "gated": trace.gated,
        "decision_scores": trace.decision_scores,
        "votes": [
            {
                "name": v.name,
                "available": v.available,
                "failed": v.failed,
                "reliability": v.reliability,
                "top": argmax_tone(v.distribution),
                "distribution": v.distribution,
            }
            for v in trace.votes
        ],
        "loudness_used_for_tone": 0.0,
    }
