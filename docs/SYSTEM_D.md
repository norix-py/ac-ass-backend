# System D — production inference (this repository)

This backend ships **System D only** as the supported production configuration.

| Knob | Value |
|---|---|
| `AUTOACE_LINGUISTIC_ENABLED` | `true` |
| `AUTOACE_ACOUSTIC_SER_ENABLED` | `true` |
| `AUTOACE_STRICT_MODELS` | `true` |
| ASR | faster-whisper `base` / `int8` |
| Text emotion | transformers (`j-hartmann/emotion-english-distilroberta-base`) |
| Acoustic SER | `superb/wav2vec2-base-superb-er` |
| Fusion weights | linguistic **0.25** / SER **0.55** / prosody **0.20** |

Historical A/B/C comparison notes (selection rationale) live in `docs/model_selection.md`.
Runtime defaults and `docker-compose.yml` lock System D — do not disable linguistic or SER heads in production.
