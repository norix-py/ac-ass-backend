# Model selection (A/B/C/D)

Disciplined comparison using **only** the three provided labeled calls.
Hidden data is never used for optimization.

**MEASURED ON THREE PROVIDED CALLS** — not expected hidden-test performance.  
**Freeze source:** `artifacts/model_selection/model_selection.json` (regenerated 2026-08-16).

## Systems tested

| ID | System | Emotion pathway | Non-emotion | Attach |
|---|---|---|---|---|
| **A** | Deterministic acoustic baseline | Prosody-dominant | Deterministic noise/quality/overlap/silence | none |
| **B** | Pretrained acoustic SER + deterministic audio | SER-dominant | Same | SER |
| **C** | Transcription / semantic emotion | ASR + text-emotion–dominant | Same | linguistic |
| **D** | Full hybrid ensemble | Linguistic + SER + prosody (`ser_priority` 0.25/0.55/0.20) | Same | both |

Strict rule: B/C/D **never** silently fall back to A.

## MEASURED ON THREE PROVIDED LABELED CALLS

| System | Providers loaded | Tone acc | Tone macro F1 | Intensity acc | Noise present | RTF | $/audio-min | Under $0.003 | Silent fallback |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **A** | prosody, non_emotion | 0.333 | 0.167 | 0.667 | 1.00 | 0.298 | 0.000397 | yes | false |
| **B** | + acoustic_ser | 0.667 | 0.556 | 0.333 | 1.00 | 1.186 | 0.001581 | yes | false |
| **C** | + transcription, text_emotion | 0.000 | 0.000 | 0.333 | 1.00 | 0.339 | 0.000451 | yes | false |
| **D** | + SER + ASR + text emotion | 0.667 | 0.556 | 0.667 | 1.00 | 0.847 | 0.001129 | yes | false |

Provider failures: **none**. `fallbacks_used`: **[]** for all evaluated systems.

LOGO mean tone macro-F1 (small-n): B and D tied at **0.667**; accuracy criterion lists B first, production selection still chooses **D** (intensity + hybrid evidence under cost).

### Confusion (System D / hybrid_ensemble evaluation)

Source: `artifacts/evaluation/confusion_matrix.csv` — **illustrative only** (`n=3`).

| true \\ pred | neutral | satisfied | upset |
|---|---:|---:|---:|
| neutral | 1 | 0 | 0 |
| satisfied | 1 | 0 | 0 |
| upset | 0 | 0 | 1 |

call_003 `satisfied` → `neutral` remains the main miss.

## ROBUSTNESS TEST RESULTS (separate)

Source: `artifacts/robustness/results.json` (System D settings at freeze; metamorphic transforms; **not** trial labels).

| Metric | Value |
|---|---|
| Cases | 26 |
| Invariance checks passed | 24 |
| Hard failures | **0** |
| Runtime errors | **0** |
| Tone stability (content-preserving) | 10 / 13 (0.769) |
| Systematic soft notes | volume transforms can flip upset→neutral |

## Why alternatives were rejected

| System | Why not production |
|---|---|
| **A** | Tone accuracy weak (0.333) |
| **B** | Matches D on tone but **worse intensity** (0.333 vs 0.667); no semantic channel |
| **C** | Tone collapses to 0.0 on this n=3 refresh; does not justify ASR alone |

## Final production selection: **System D**

| Setting | Value |
|---|---|
| `linguistic_enabled` | **true** |
| `acoustic_ser_enabled` | **true** |
| Fusion | 0.25 / 0.55 / 0.20 |
| `strict_models` | **true** |
| ASR | faster-whisper `base` int8 |
| Text emotion | transformers |
| Acoustic SER | `superb/wav2vec2-base-superb-er` |

Compose: `docker-compose.prod.yml`. Details: `docs/deployment.md`, `docs/cost_latency.md`.

## Re-run

```bash
KMP_DUPLICATE_LIB_OK=TRUE .venv312/bin/python scripts/model_selection.py --batch artifacts/labeled
```
