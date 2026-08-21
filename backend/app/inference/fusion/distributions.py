"""Tone distribution algebra for fusion (normalize, entropy, mix, soft gates)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

from app.domain.schema import EmotionalTone
from app.inference.fusion.config import TONE_ORDER


def empty_distribution() -> dict[str, float]:
    return {tone: 0.0 for tone in TONE_ORDER}


def normalize(probs: Mapping[str, float] | None) -> dict[str, float]:
    out = empty_distribution()
    if not probs:
        out[EmotionalTone.NEUTRAL.value] = 1.0
        return out
    for tone in TONE_ORDER:
        out[tone] = max(0.0, float(probs.get(tone, 0.0)))
    total = sum(out.values())
    if total <= 0:
        out[EmotionalTone.NEUTRAL.value] = 1.0
        return out
    return {k: v / total for k, v in out.items()}


def entropy(probs: Mapping[str, float]) -> float:
    p = normalize(probs)
    h = 0.0
    for v in p.values():
        if v > 1e-12:
            h -= v * math.log(v)
    return float(h)


def peak_mass(probs: Mapping[str, float]) -> float:
    p = normalize(probs)
    return float(max(p.values())) if p else 0.0


def argmax_tone(probs: Mapping[str, float]) -> str:
    p = normalize(probs)
    return max(p.items(), key=lambda kv: kv[1])[0]


def top_two_margin(probs: Mapping[str, float]) -> float:
    p = normalize(probs)
    ordered = sorted(p.values(), reverse=True)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    return float(ordered[0] - ordered[1])


def mix_weighted(
    sources: Iterable[tuple[Mapping[str, float], float]],
) -> dict[str, float]:
    """Linear mixture of distributions with non-negative weights."""
    acc = empty_distribution()
    weight_sum = 0.0
    for dist, weight in sources:
        w = max(0.0, float(weight))
        if w <= 0:
            continue
        normed = normalize(dist)
        weight_sum += w
        for tone in TONE_ORDER:
            acc[tone] += w * normed[tone]
    if weight_sum <= 0:
        return normalize({EmotionalTone.NEUTRAL.value: 1.0})
    return normalize(acc)


def apply_temperature(probs: Mapping[str, float], temperature: float) -> dict[str, float]:
    """Softmax temperature on an already-normalized distribution (via power)."""
    p = normalize(probs)
    t = max(1e-3, float(temperature))
    if abs(t - 1.0) < 1e-9:
        return p
    powered = {k: (v ** (1.0 / t)) if v > 0 else 0.0 for k, v in p.items()}
    return normalize(powered)


def scale_tone(probs: Mapping[str, float], tone: str, factor: float) -> dict[str, float]:
    p = normalize(probs)
    if tone not in p:
        return p
    p[tone] = max(0.0, p[tone] * max(0.0, factor))
    return normalize(p)


def add_mass(probs: Mapping[str, float], tone: str, amount: float) -> dict[str, float]:
    p = normalize(probs)
    if tone not in p:
        return p
    p[tone] = max(0.0, p[tone] + amount)
    return normalize(p)


def non_neutral_mass(probs: Mapping[str, float]) -> float:
    p = normalize(probs)
    return float(1.0 - p.get(EmotionalTone.NEUTRAL.value, 0.0))


def positive_mass(probs: Mapping[str, float]) -> float:
    p = normalize(probs)
    return float(p.get(EmotionalTone.SATISFIED.value, 0.0))


def escalation_mass(probs: Mapping[str, float]) -> float:
    p = normalize(probs)
    return float(
        p.get(EmotionalTone.UPSET.value, 0.0)
        + p.get(EmotionalTone.DISTRESSED.value, 0.0)
        + 0.5 * p.get(EmotionalTone.FRUSTRATED.value, 0.0)
    )


def mean_pairwise_disagreement(distributions: list[Mapping[str, float]]) -> float:
    """Average total-variation distance between providers — 0 = full agreement."""
    norms = [normalize(d) for d in distributions if d]
    if len(norms) < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for i in range(len(norms)):
        for j in range(i + 1, len(norms)):
            tv = 0.5 * sum(abs(norms[i][t] - norms[j][t]) for t in TONE_ORDER)
            total += tv
            pairs += 1
    return float(total / pairs) if pairs else 0.0


def top_label_agreement(distributions: list[Mapping[str, float]]) -> float:
    if not distributions:
        return 0.0
    tops = [argmax_tone(d) for d in distributions]
    if not tops:
        return 0.0
    mode = max(set(tops), key=tops.count)
    return tops.count(mode) / len(tops)
