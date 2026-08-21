"""Optional acoustic-event classifiers for noise-type hints.

Heuristic by default (no heavy deps). Transformers/AudioSet-style engines are
optional and used **only** for type — never for presence/severity.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from app.inference.non_emotion.thresholds import NORMALIZED_NOISE_TYPES, NonEmotionThresholds

logger = logging.getLogger("autoace.non_emotion.events")


@dataclass(frozen=True)
class EventHint:
    label: str
    confidence: float
    source: str
    raw_label: str = ""
    # Top aggregated (label → mass) evidence for debugging / provider logs.
    evidence: tuple[tuple[str, float], ...] = field(default_factory=tuple)
    details: dict[str, Any] = field(default_factory=dict)


class AcousticEventClassifier(Protocol):
    name: str

    def classify(self, samples: np.ndarray, sample_rate: int) -> EventHint | None: ...


# Maps loose AudioSet-like / heuristic tags → concise normalized names.
TAG_TO_NORMALIZED: dict[str, str] = {
    # Deliberately omit bare "speech" — telephony always has speech;
    # mapping it to office chatter over-fires on every call.
    "conversation": "office chatter",
    "chatter": "office chatter",
    "crowd": "office chatter",
    "hubbub": "office chatter",
    "babble": "office chatter",
    "music": "music",
    "singing": "music",
    "song": "music",
    "musical_instrument": "music",
    "vehicle": "road noise",
    "car": "road noise",
    "traffic": "road noise",
    "engine": "road noise",
    "road": "road noise",
    "motor_vehicle": "road noise",
    "automobile": "road noise",
    "truck": "road noise",
    "bus": "road noise",
    "television": "TV",
    "tv": "TV",
    "radio": "TV",
    "broadcast": "TV",
    "television receiver": "TV",
    "typing": "keyboard typing",
    "keyboard": "keyboard typing",
    "click": "keyboard typing",
    "typewriter": "keyboard typing",
    "computer_keyboard": "keyboard typing",
    "wind": "wind",
    "wind_noise": "wind",
    "howl": "wind",
    "mechanical": "mechanical noise",
    "machine": "mechanical noise",
    "tools": "mechanical noise",
    "hum": "mechanical noise",
    "power_tool": "mechanical noise",
    "drill": "mechanical noise",
    "static": "sharp static",
    "sharp_static": "sharp static",
    "hiss": "sharp static",
    "crackling": "sharp static",
    "crackle": "sharp static",
    "distortion": "sharp static",
    "white_noise": "sharp static",
    "pink_noise": "sharp static",
    "noise": "sharp static",
    "static electricity": "sharp static",
}


# Labels that are speech-content rather than background-noise type.
# Pure speech must NOT become "office chatter" — that collapses every call
# with talk into a false noise category.
_SPEECH_LIKE_TAGS = {
    "speech",
    "male speech",
    "female speech",
    "child speech",
    "narration",
    "monologue",
    "whispering",
}

# Only these speech-*adjacent* tags count as environmental chatter.
_CHATTER_TAGS = {
    "conversation",
    "crowd",
    "hubbub",
    "babble",
    "chatter",
    "children playing",
    "crowd murmuring",
}


class HeuristicEventClassifier:
    """Spectral/temporal heuristics → normalized noise type. No pretrained weights."""

    name = "heuristic_events"

    def __init__(self, thresholds: NonEmotionThresholds | None = None) -> None:
        self.thresholds = thresholds or NonEmotionThresholds()

    def classify(self, samples: np.ndarray, sample_rate: int) -> EventHint | None:
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if samples.size < sample_rate // 4:
            return None

        # Frame stats
        frame = max(512, sample_rate // 40)
        hop = frame // 2
        n = 1 + max(0, (samples.size - frame) // hop)
        if n < 2:
            return None
        centroids = []
        flatnesses = []
        zcrs = []
        rms_vals = []
        for i in range(n):
            chunk = samples[i * hop : i * hop + frame]
            if chunk.size < frame:
                break
            window = np.hanning(frame)
            spectrum = np.abs(np.fft.rfft(chunk * window)) + 1e-12
            power = spectrum**2
            freqs = np.fft.rfftfreq(frame, d=1.0 / sample_rate)
            centroids.append(float(np.sum(freqs * power) / np.sum(power)))
            geo = float(np.exp(np.mean(np.log(power))))
            flatnesses.append(geo / float(np.mean(power)))
            signs = np.sign(chunk)
            signs[signs == 0] = 1
            zcrs.append(float(np.mean(signs[1:] * signs[:-1] < 0)))
            rms_vals.append(float(np.sqrt(np.mean(chunk**2) + 1e-12)))

        centroid = float(np.median(centroids))
        flatness = float(np.median(flatnesses))
        zcr = float(np.median(zcrs))
        rms_cv = float(np.std(rms_vals) / (np.mean(rms_vals) + 1e-12))
        # Crest of frame RMS series for impulsive static
        peak_rms = float(np.max(rms_vals)) if rms_vals else 0.0
        mean_rms = float(np.mean(rms_vals) + 1e-12)
        crest = peak_rms / mean_rms

        # Sharp static / crackle: high ZCR + impulsive crest + elevated flatness
        if zcr > 0.16 and crest >= 2.8 and flatness > 0.25 and centroid > 2000:
            return EventHint(
                "sharp static",
                min(0.7, 0.45 + 0.1 * crest),
                self.name,
                raw_label="heuristic_static",
            )
        # Impulsive / high-ZCR midband → keyboard-like
        if zcr > 0.18 and rms_cv > 0.55 and 1500 < centroid < 5500:
            return EventHint("keyboard typing", 0.55, self.name, raw_label="heuristic_typing")
        # Television-like: midband broadband with speech-ish modulation, not pure tone
        if 900 <= centroid <= 4000 and 0.18 <= flatness <= 0.55 and 0.4 <= rms_cv <= 1.2:
            return EventHint("TV", 0.52, self.name, raw_label="heuristic_tv")
        # Low-frequency broadband → road / mechanical
        if centroid < 800 and flatness > 0.35:
            label = "road noise" if zcr > 0.08 else "mechanical noise"
            return EventHint(label, 0.5, self.name, raw_label=f"heuristic_{label}")
        # Tonal / harmonic → music
        if flatness < 0.15 and 400 < centroid < 4000 and rms_cv < 0.45:
            return EventHint("music", 0.5, self.name, raw_label="heuristic_music")
        # Mid/high chatter-ish
        if 800 <= centroid <= 3500 and 0.15 <= flatness <= 0.45 and rms_cv > 0.35:
            return EventHint("office chatter", 0.48, self.name, raw_label="heuristic_chatter")
        # Very high-band airy → wind
        if centroid > 4500 and flatness > 0.4:
            return EventHint("wind", 0.48, self.name, raw_label="heuristic_wind")
        return None


class StubEventClassifier:
    name = "stub_events"

    def __init__(self, hint: EventHint | None = None) -> None:
        self._hint = hint

    def classify(self, samples: np.ndarray, sample_rate: int) -> EventHint | None:
        return self._hint


class TransformersAcousticEventClassifier:
    """
    Local pretrained AudioSet-style event classifier.

    Type-only: presence/severity remain in the deterministic noise head.
    Temporally aggregates window scores; does not invent a type at low confidence.
    """

    name = "transformers_events"
    DEFAULT_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"

    def __init__(
        self,
        thresholds: NonEmotionThresholds | None = None,
        *,
        model_name: str | None = None,
        window_seconds: float = 1.0,
        hop_seconds: float = 0.5,
        max_windows: int = 24,
        top_k: int = 8,
    ) -> None:
        self.thresholds = thresholds or NonEmotionThresholds()
        self.model_name = (
            (model_name or self.thresholds.event_model_name or "").strip() or self.DEFAULT_MODEL
        )
        self.window_seconds = window_seconds
        self.hop_seconds = hop_seconds
        self.max_windows = max_windows
        self.top_k = top_k
        self._pipeline: Any = None
        self._load_error: str | None = None

    def _load(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        if self._load_error is not None:
            raise RuntimeError(self._load_error)
        try:
            from transformers import pipeline
        except ImportError as exc:
            self._load_error = "transformers not installed"
            raise RuntimeError(self._load_error) from exc
        try:
            import torch

            device = 0 if torch.cuda.is_available() else -1
        except Exception:  # noqa: BLE001
            device = -1
        logger.info("loading_acoustic_event_model model=%s device=%s", self.model_name, device)
        try:
            self._pipeline = pipeline(
                "audio-classification",
                model=self.model_name,
                top_k=self.top_k,
                device=device,
            )
        except Exception as exc:  # noqa: BLE001
            self._load_error = str(exc)
            raise RuntimeError(f"failed to load event model: {exc}") from exc
        return self._pipeline

    def classify(self, samples: np.ndarray, sample_rate: int) -> EventHint | None:
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if samples.size < max(int(0.25 * sample_rate), 1024):
            return None
        try:
            clf = self._load()
        except RuntimeError as exc:
            logger.warning("acoustic_event_model_unavailable err=%s", exc)
            return None

        win = max(int(self.window_seconds * sample_rate), sample_rate // 2)
        hop = max(int(self.hop_seconds * sample_rate), win // 2)
        if samples.size < win:
            windows = [samples]
        else:
            starts = list(range(0, max(1, samples.size - win + 1), hop))
            if len(starts) > self.max_windows:
                # Uniform temporal subsample — avoid only looking at the head.
                idx = np.linspace(0, len(starts) - 1, num=self.max_windows).astype(int)
                starts = [starts[i] for i in idx]
            windows = [samples[s : s + win] for s in starts]

        tag_mass: dict[str, float] = defaultdict(float)
        raw_mass: dict[str, float] = defaultdict(float)
        window_hits = 0
        for chunk in windows:
            if chunk.size < win // 2:
                continue
            try:
                raw = clf({"array": chunk.astype(np.float32), "sampling_rate": int(sample_rate)})
            except Exception:  # noqa: BLE001
                continue
            items = raw if isinstance(raw, list) else [raw]
            window_hits += 1
            for item in items:
                if not isinstance(item, dict):
                    continue
                label = str(item.get("label") or "").strip()
                score = float(item.get("score") or 0.0)
                if not label or score <= 0:
                    continue
                raw_mass[label] += score
                key = label.strip().lower()
                # Skip pure speech tags entirely for noise-*type* voting.
                if any(t == key or t in key for t in _SPEECH_LIKE_TAGS):
                    if not any(t in key for t in _CHATTER_TAGS):
                        continue
                mapped = normalize_event_label(label)
                if mapped is None:
                    mapped = _soft_map_audioset(label)
                if mapped is None:
                    continue
                tag_mass[mapped] += score

        if not tag_mass or window_hits == 0:
            return None

        total = sum(tag_mass.values()) or 1.0
        ranked = sorted(
            ((lab, mass / total) for lab, mass in tag_mass.items()),
            key=lambda kv: kv[1],
            reverse=True,
        )
        top_label, top_mass = ranked[0]
        raw_top = max(raw_mass.items(), key=lambda kv: kv[1])[0] if raw_mass else top_label
        raw_top_key = str(raw_top).strip().lower()
        speech_dominated = any(
            t == raw_top_key or t in raw_top_key for t in _SPEECH_LIKE_TAGS
        ) and not any(t in raw_top_key for t in _CHATTER_TAGS)

        # Telephony speech often leaks into AudioSet "Music"/"Singing". When the
        # dominant raw tag is speech, do not force music — prefer the next
        # non-music environmental label, or abstain (unspecified upstream).
        speech_leak_music = False
        if speech_dominated and top_label == "music":
            speech_leak_music = True
            alt = next((lab for lab, _ in ranked if lab != "music"), None)
            if alt is not None:
                top_label = alt
                top_mass = dict(ranked).get(alt, 0.0)
            else:
                return None

        # Require clear dominant mass after speech filtering; else unspecified.
        min_mass = 0.32 if speech_leak_music else 0.28
        if top_mass < min_mass:
            return None
        conf = float(min(0.88, 0.30 + 0.70 * top_mass))
        if speech_leak_music:
            conf = min(conf, 0.55)
        details = {
            "model": self.model_name,
            "windows": window_hits,
            "dominant_raw": raw_top,
            "top_normalized": ranked[:5],
            "top_raw": sorted(raw_mass.items(), key=lambda kv: kv[1], reverse=True)[:5],
            "speech_filtered": True,
            "speech_leak_music": speech_leak_music,
        }
        return EventHint(
            label=top_label,
            confidence=conf,
            source=self.name,
            raw_label=str(raw_top),
            evidence=tuple((lab, float(m)) for lab, m in ranked[:6]),
            details=details,
        )


class HybridEventClassifier:
    """
    Conservative hybrid: pretrained type + heuristic type.

    - Presence remains independent (this class never sees presence).
    - Agreement → accept with higher confidence.
    - Conflict without a clear margin → low confidence (→ unspecified upstream).
    - Weak pretrained never overrides a stronger heuristic, and vice versa.
    """

    name = "hybrid_events"

    def __init__(
        self,
        thresholds: NonEmotionThresholds | None = None,
        *,
        heuristic: AcousticEventClassifier | None = None,
        transformers: AcousticEventClassifier | None = None,
    ) -> None:
        self.thresholds = thresholds or NonEmotionThresholds()
        self.heuristic = heuristic or HeuristicEventClassifier(self.thresholds)
        self.transformers = transformers or TransformersAcousticEventClassifier(self.thresholds)

    def classify(self, samples: np.ndarray, sample_rate: int) -> EventHint | None:
        h = self.heuristic.classify(samples, sample_rate)
        t = self.transformers.classify(samples, sample_rate)
        min_conf = float(self.thresholds.noise_type_min_confidence)

        def _pack(
            label: str,
            conf: float,
            source: str,
            *,
            raw: str = "",
            extra: dict[str, Any] | None = None,
        ) -> EventHint:
            evidence = ()
            details: dict[str, Any] = {
                "heuristic": None if h is None else {"label": h.label, "confidence": h.confidence},
                "transformers": None
                if t is None
                else {
                    "label": t.label,
                    "confidence": t.confidence,
                    "raw_label": t.raw_label,
                    "evidence": list(t.evidence),
                },
            }
            if extra:
                details.update(extra)
            if t is not None and t.evidence:
                evidence = t.evidence
            return EventHint(
                label=label,
                confidence=float(conf),
                source=source,
                raw_label=raw,
                evidence=evidence,
                details=details,
            )

        if t is None and h is None:
            return None
        if t is None:
            return h
        if h is None:
            # Transformers-only: accept only if confident; else let upstream unspecified.
            # Speech→music leakage is treated as weak even if score looks high.
            leak = bool((t.details or {}).get("speech_leak_music"))
            if leak:
                return _pack(
                    t.label,
                    min(t.confidence, min_conf - 0.05),
                    "hybrid_transformers_speech_leak",
                    raw=t.raw_label,
                    extra={"speech_leak_music": True},
                )
            if t.confidence >= min_conf:
                return t
            return _pack(
                t.label,
                min(t.confidence, min_conf - 0.05),
                "hybrid_transformers_weak",
                raw=t.raw_label,
            )

        if h.label == t.label:
            return _pack(
                h.label,
                min(0.92, max(h.confidence, t.confidence) + 0.08),
                "hybrid_agree",
                raw=t.raw_label or h.raw_label,
            )

        # Conflict: require a clear confidence margin; otherwise stay unspecified.
        if t.confidence >= min_conf and t.confidence >= h.confidence + 0.12:
            return _pack(
                t.label,
                t.confidence * 0.92,
                "hybrid_transformers_margin",
                raw=t.raw_label,
                extra={"conflict": True},
            )
        if h.confidence >= min_conf and h.confidence >= t.confidence + 0.08:
            return _pack(
                h.label,
                h.confidence * 0.92,
                "hybrid_heuristic_margin",
                raw=h.raw_label,
                extra={"conflict": True},
            )
        # Ambiguous conflict → return best label with intentionally low confidence
        # so analyze_noise emits unspecified rather than forcing a category.
        best = t if t.confidence >= h.confidence else h
        return _pack(
            best.label,
            min(best.confidence, min_conf - 0.05),
            "hybrid_conflict_low",
            raw=getattr(best, "raw_label", "") or "",
            extra={"conflict": True, "forced": False},
        )


def _soft_map_audioset(raw: str) -> str | None:
    key = raw.strip().lower().replace("-", " ").replace("_", " ")
    # Prefer longer tag matches first
    candidates = sorted(TAG_TO_NORMALIZED.items(), key=lambda kv: len(kv[0]), reverse=True)
    for tag, mapped in candidates:
        tag_sp = tag.replace("_", " ")
        if tag_sp in key or tag in key.replace(" ", "_"):
            return mapped
    return None


def normalize_event_label(raw: str) -> str | None:
    key = raw.strip().lower().replace("-", " ").replace("_", " ")
    key_compact = key.replace(" ", "_")
    if key in NORMALIZED_NOISE_TYPES:
        return key
    # Accept concise aliases used in docs / open-text guidance
    aliases = {
        "television": "TV",
        "static": "sharp static",
        "sharp static": "sharp static",
    }
    if key in aliases:
        return aliases[key]
    if key_compact in TAG_TO_NORMALIZED:
        return TAG_TO_NORMALIZED[key_compact]
    for tag, mapped in TAG_TO_NORMALIZED.items():
        if tag.replace("_", " ") in key or tag in key_compact:
            return mapped
    return None


def build_event_classifier(
    thresholds: NonEmotionThresholds,
) -> AcousticEventClassifier:
    engine = thresholds.event_engine.lower().strip()
    if not thresholds.event_enabled or engine in {"off", "none"}:
        return StubEventClassifier(None)
    if engine == "stub":
        return StubEventClassifier(None)
    if engine in {"heuristic", "default"}:
        return HeuristicEventClassifier(thresholds)
    if engine in {"transformers", "audioset", "ast"}:
        return TransformersAcousticEventClassifier(thresholds)
    if engine in {"hybrid", "conservative_hybrid"}:
        return HybridEventClassifier(thresholds)
    # Unknown → heuristic fallback without failing the batch
    return HeuristicEventClassifier(thresholds)
