# Cost & latency — System D production budget

Supports the claim that **System D inference costs ≤ $0.003 per audio minute**.

**Source of truth (regenerated at freeze):** `artifacts/benchmark/latest.json`
(`generated_at: 2026-08-15T20:27:14Z`) and `artifacts/benchmark/system_d_production.md`.

> Dollar figures are **estimates** from wall time × operator hourly rates — **not** invoices.  
> **WORKSTATION measurement** below. Re-measure on the public deploy host before quoting SLA cost; do not treat these as final deployed-host numbers.

## How to re-run

```bash
KMP_DUPLICATE_LIB_OK=TRUE .venv312/bin/python scripts/benchmark_system_d_production.py \
  --labeled-dir artifacts/labeled \
  --compute-type int8 \
  --machine-usd-per-hour 0.08
```

## Hardware (this freeze run)

| Item | Value |
|---|---|
| Host | macOS 15.7 (x86_64), 8 logical CPUs |
| Accelerator | CPU only (`cuda_available: false`) |
| Python / Torch | 3.12.4 / 2.2.2 |
| Assumed machine rate | **$0.08 / hour** |

**BLOCKED for public-host cost:** no production VM was available at freeze; re-run the same script on the deploy machine and replace this section.

## Model / pipeline configuration (production System D)

| Setting | Value |
|---|---|
| Provider | `baseline_v1` (hybrid) |
| Linguistic ASR | On — faster-whisper `base`, `int8` |
| Text emotion | On — transformers |
| Acoustic SER | On — `superb/wav2vec2-base-superb-er` |
| Fusion | `ser_priority` **0.25 / 0.55 / 0.20** |
| Strict models | **true** (no silent fallback) |

## PRODUCTION COST/LATENCY (workstation freeze)

### Cold start

| Metric | Value |
|---|---|
| Model load wall (cached weights) | **6.535 s** |
| ASR / semantic / SER ready | true / true / true |
| `fallback_detected` | **false** |
| RSS after load | ~536 MB |

Cold-start load is **not** amortized into headline $/audio-minute.

### Steady-state (labeled + fixtures, models warm)

| Metric | Value |
|---|---|
| Overall RTF | **0.6789** |
| Overall est. $/audio-minute | **$0.000905** |
| Under $0.003 ceiling | **PASS** (`ceiling_pass: true`) |
| Peak RSS | ~1.52 GB |
| Throughput | ~89 audio-min / wall-hour |

### Labeled-calls-only slice (still cost/latency — not accuracy)

| Metric | Value |
|---|---|
| Overall RTF | **0.9336** |
| Est. $/audio-minute | **$0.001245** |

Separate from **MEASURED ON THREE PROVIDED LABELED CALLS** accuracy metrics in
`docs/model_selection.md` / `artifacts/evaluation/`.

## Formula

`$ / audio-min ≈ (machine_usd_per_hour × utilization) / (60 / RTF)`  
with `RTF = processing_s / audio_s`. Download time excluded when cache warm.

## Related

- `docs/model_selection.md` — System D selection  
- `docs/deployment.md` — deploy host requirements  
- `docs/final_submission_report.md` — freeze status  
