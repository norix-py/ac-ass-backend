# AutoAce Voice Tone and Background Noise — Architecture

This document is the system architecture for the AutoAce AI Voice Tone and Background Noise Technical Trial. The trial PDF is the authoritative product contract. This architecture implements that contract; it does not add product requirements that contradict it.

**Contract source:** `voice_tone_background_noise_dashboard_trial.pdf`  
**Deadline:** Friday, 7:00 p.m. Eastern Time  
**Cost ceiling:** ≤ $0.003 per audio minute for the production inference path

---

## 1. Problem and non-goals

The system analyzes production call audio and returns a fixed structured prediction per clip. Hidden-set generalization is the primary accuracy objective (45% of evaluation weight). The three labeled production calls are calibration and evaluation data only. They are not a training corpus for a large supervised model.

**In scope**

- Local/self-hosted inference by default
- Exact required output schema
- Hosted login dashboard
- Folder or ZIP batch upload with CSV manifest
- Per-file failure isolation
- Original filename preservation
- Cost and latency instrumentation
- Reproducible batch analysis suitable for production integration

**Out of scope for this trial**

- Training a large SER or AED model from the three labeled calls
- Sending production audio to external APIs on the default path
- Real-time streaming / telephony barge-in
- Multi-tenant SaaS beyond a simple evaluator login
- Kubernetes, message queues, or other infrastructure not required to host a reliable batch dashboard

---

## 2. Required output contract

Every successful clip analysis MUST return exactly these fields, with the enumerated values used verbatim.

| Field | Type | Allowed values | Meaning |
|---|---|---|---|
| `emotional_tone` | enum | `neutral` \| `satisfied` \| `frustrated` \| `upset` \| `distressed` | Primary customer emotional tone |
| `emotional_intensity` | enum | `low` \| `medium` \| `high` | Strength of that tone |
| `background_noise_present` | boolean | `true` \| `false` | Meaningful non-speech background sound |
| `background_noise_type` | string | open text, or `""` | Dominant noise description; empty when no meaningful noise |
| `background_noise_severity` | enum | `none` \| `low` \| `medium` \| `high` | How much noise affects the call |
| `audio_quality` | enum | `clear` \| `slightly_impaired` \| `severely_impaired` | Technical quality, independent of emotion |
| `speaker_overlap_present` | boolean | `true` \| `false` | Overlap enough to affect understanding or analysis |
| `long_silence_present` | boolean | `true` \| `false` | Unusually long silence / dead air |
| `confidence` | number | `0.0`–`1.0` | Confidence in the overall result |

**Logical independence (scored separately):**

- Do not infer frustration or distress solely from loudness.
- Do not infer background noise solely from poor audio quality.
- Barely perceptible artifacts are not background noise.
- `background_noise_type` is `""` when `background_noise_present` is false.
- `background_noise_severity` is `none` when no meaningful noise is present.

Tone definitions from the contract:

- **neutral:** no clear positive or negative emotion
- **satisfied:** pleased, relieved, appreciative, or clearly positive
- **frustrated:** annoyed, impatient, or dissatisfied without strong anger or distress
- **upset:** clearly angry, agitated, or strongly dissatisfied
- **distressed:** highly emotional, overwhelmed, panicked, crying, or otherwise emotionally escalated

Intensity:

- **low:** subtle or mild
- **medium:** clear and sustained
- **high:** strong, escalated, or likely to require attention

Noise severity:

- **none:** no meaningful noise
- **low:** audible but does not interfere
- **medium:** occasionally interferes with understanding
- **high:** materially impairs the conversation or analysis

Audio quality considers distortion, clipping, echo, static, low volume, muffled speech, robotic audio, and packet loss — not emotional content.

---

## 3. Components

The application is a small monolith with a clear internal boundary between API, batch orchestration, analysis pipeline, and persistence. No extra runtime services are required beyond the API process, the static frontend, FFmpeg, and a local SQLAlchemy database.

```
Browser dashboard
        |
        v
 FastAPI application
  ├── auth
  ├── batch API
  ├── analysis orchestrator
  ├── instrumentation
  └── persistence (SQLAlchemy)
        |
        v
 Analysis pipeline
  ├── audio ingest (FFmpeg)
  ├── feature extractor
  ├── emotion provider        } interchangeable
  ├── noise provider          } behind interfaces
  ├── quality provider        }
  ├── overlap provider        }
  ├── silence provider        }
  └── fusion / calibration
        |
        v
 SQLite + artifacts/ (original filenames preserved)
```

### 3.1 Frontend (`frontend/`)

React + TypeScript + Vite SPA.

Screens:

1. Login
2. Batch upload (folder or ZIP + implied CSV inside the archive)
3. Batch status (validation issues, per-file progress, per-file errors)
4. Results table using the required schema
5. Download predictions as CSV and JSON, keyed by original filename

The frontend never runs models. It talks only to the FastAPI backend.

### 3.2 Backend (`backend/`)

Python 3.11+, FastAPI, Pydantic v2, SQLAlchemy.

Responsibilities:

- Session authentication for the hosted evaluator login
- Accept ZIP/folder uploads
- Validate batch shape and CSV manifest
- Enqueue/process clips with per-file isolation
- Run the analysis pipeline
- Persist predictions, errors, latency, and cost estimates
- Serve downloadable CSV/JSON
- Expose health and metrics endpoints

### 3.3 Analysis pipeline (`backend/app/analysis/`)

Deterministic acoustic features plus local pretrained models, fused and calibrated. Each analyzer sits behind a Protocol so experiments can swap implementations without changing API or persistence.

### 3.4 Persistence

SQLAlchemy with SQLite by default (Postgres-compatible models; no extra database container unless later needed). File artifacts stored on local disk under `artifacts/`.

### 3.5 Configuration (`backend/app/config/`)

YAML + environment overlays. All important thresholds, mapping tables, cost rates, and provider selections live here. No magic constants in analyzer code.

### 3.6 Experiment tooling (`scripts/`, `tests/`)

Offline evaluation against labeled calls, leave-one-call-out / grouped validation, confusion matrices, and provider A/B comparison. Experiments write to `artifacts/experiments/`, never mutate production config accidentally.

### 3.7 Deployment (`docker/`)

Docker Compose: backend API, frontend static server or nginx, shared volume for artifacts. FFmpeg is installed in the backend image. Models are baked in or mounted read-only.

---

## 4. Request flow

### 4.1 Login

1. Evaluator opens the hosted URL.
2. Submits username/password.
3. Backend verifies a hashed credential from configuration/environment.
4. Server issues an HTTP-only session cookie.
5. Subsequent API calls require that session.

No OAuth, SSO, or identity provider. The contract requires working login credentials, not a multi-tenant identity platform.

### 4.2 Single-clip analysis (internal; used by batch)

```
original filename + bytes
        -> decode/normalize (FFmpeg)
        -> feature extraction
        -> parallel provider calls (emotion, noise, quality, overlap, silence)
        -> fusion + calibration
        -> Pydantic schema validation
        -> persist prediction + timings + cost
        -> return schema JSON
```

The original filename is the identity of the clip from upload through download. Internal storage may add a batch UUID prefix on disk, but the recorded `name` is always the original basename including extension.

### 4.3 Dashboard batch analysis

```
POST /api/auth/login
POST /api/batches                  (ZIP or multi-file upload)
GET  /api/batches/{id}             (status, validation, progress)
GET  /api/batches/{id}/results     (predictions + errors)
GET  /api/batches/{id}/download    (csv|json)
```

Processing may run in-process with a bounded worker pool. A message queue is unnecessary for trial-scale batches.

---

## 5. Model pipeline

Production inference is a **hybrid local pipeline**: pretrained models + deterministic acoustic features + calibrated fusion.

This is the default because:

- Three labeled calls cannot support training a large model from scratch.
- Hidden-set generalization matters more than fitting those three calls.
- Local models keep audio inside AutoAce-controlled infrastructure.
- CPU/GPU inference on a single VM is expected to stay under $0.003/min.
- Emotion, noise, and quality are scored separately, so they must be separate heads.

### 5.1 Stage A — Ingest and normalize

FFmpeg decodes common call formats (`wav`, `mp3`, `m4a`, `flac`, `ogg`, and others FFmpeg supports) into a canonical **in-memory** PCM analysis representation. The original upload is never rewritten.

Canonical analysis stream:

- mono float32
- configured sample rate (default **16 kHz**, `AUTOACE_ANALYSIS_SAMPLE_RATE`)
- peak / RMS recorded as metadata only — **not** used as emotion signals
- source container, codec, sample rate, and channel count recorded via `ffprobe` when available (soundfile fallback for simple PCM)

Implementation notes (as built):

- WAV/FLAC/OGG may be read directly with `soundfile` + SciPy resampling for speed; other containers go through FFmpeg to a temporary analysis WAV that is discarded after load.
- Long calls are split with configurable overlapping windows (`segment_max_duration_seconds`, `segment_hop_seconds`). Overlap plus a small `segment_boundary_guard_seconds` expansion reduces loss of short emotional events near boundaries.
- Decode failures raise `AudioDecodeError` and are intended to become per-file batch failures, not batch aborts.

Unsupported or corrupt files fail that file only.

### 5.2 Stage B — Deterministic acoustic features

Computed for every clip, independent of learned models:

| Feature family | Used for |
|---|---|
| RMS, peak, crest factor, clipping ratio | quality, not emotion |
| Noise floor, estimated SNR, spectral flatness | noise presence/severity, quality |
| Spectral centroid / bandwidth / rolloff | muffling / quality |
| Zero-crossing rate, silence ratio | silence / activity support |
| Pitch (F0) mean/range/jitter, speaking-rate proxies, pause stats | emotion intensity / tone cues (later) |
| Frame-energy discontinuities | packet loss / robotic artifacts (later) |
| Echo / double-talk proxies (late residual energy) | quality and overlap (later) |
| VAD segments and gap durations | long silence, overlap support (later) |
| Event-like signatures (low-frequency rumble, music tonality, keyboard transients) | noise type (later) |

The first block (RMS through silence ratio) is implemented in `app.features.acoustic` using NumPy/SciPy. Additional families above remain planned for the baseline analyzer phase.

### 5.3 Stage C — Independent learned/heuristic providers

Each provider returns its own structured partial result plus a provider-local confidence. Providers **must not** write another provider’s field.

1. **Emotion provider**  
   Local speech-emotion recognition (pretrained wav2vec2 / similar SER checkpoint) producing a distribution over a source label set, then a configured mapping into `{neutral, satisfied, frustrated, upset, distressed}`. Intensity is derived from distribution mass, pitch/energy dynamics, and duration of non-neutral evidence — not from absolute loudness alone.

2. **Noise provider**  
   Local audio-event model (YAMNet / PANNs-class AudioSet tags) plus SNR and noise-floor features. Presence requires both a meaningful noise-floor/event signal and a severity above the configured “barely perceptible” cutoff. Type is a short phrase from a configured tag→description map, with a conservative fallback such as `"unspecified background noise"`. Type is `""` when presence is false.

3. **Quality provider**  
   Deterministic first. Maps clipping, SNR, bandwidth, discontinuity, echo, and low-level RMS onto `{clear, slightly_impaired, severely_impaired}`. Poor quality does not set `background_noise_present`.

4. **Overlap provider**  
   Local VAD plus overlap heuristics (simultaneous voiced energy / residual after a primary pitch track). Optional local diarization can be swapped in behind the same interface. Conservative: brief collisions below the configured duration do not count.

5. **Silence provider**  
   Local VAD. `long_silence_present` is true when a contiguous non-speech gap exceeds the configured duration, or when the speech duty cycle is below a configured floor for a clip long enough to make that meaningful.

### 5.4 Stage D — Fusion and calibration

A deterministic fusion engine, not an LLM (`app.inference.fusion.FusionEngine`):

- Takes provider outputs + acoustic features + `CalibrationConfig` thresholds/weights.
- Enforces schema invariants (noise type empty iff no meaningful noise; severity `none` iff no meaningful noise).
- Mixes linguistic, acoustic SER, and prosody emotion distributions with soft gates (satisfied needs positive evidence; distressed needs a higher bar; neutral stays viable under disagreement).
- Computes overall `confidence` from agreement, entropy, SNR/quality, speech density, and component failures.
- Never “corrects” emotion because the audio is loud, and never “corrects” noise because quality is poor.
- Offline weight search via `scripts/calibrate_fusion.py` writes aggregate metrics only — never hard-codes labeled-call outcomes into production rules.

### 5.5 Baseline vs production path

The contract requires a simple baseline before a complex system, and comparison of at least two materially different approaches.

| Path | Description | Role |
|---|---|---|
| `features_baseline` / `baseline_v1` | Acoustic features + configured rules (**implemented**) | First runnable analyzer; leakage-safe; cheap |
| `pretrained_fusion` | Baseline features + local SER + local AED + fusion | Planned default production path |
| `optional_external_llm` | Audio-capable LLM API | **Disabled by default.** May exist behind the same interface for experimentation only. Must never be the production path unless it is explicitly enabled, disclosed (model, price, retention, data egress), and still meets the cost ceiling. |

Current default provider: `baseline_v1` (`app.inference.baseline_v1`). Emotional tone is produced by `FusionEngine` over prosody plus any attached linguistic / SER evidence; absolute loudness is never used as an anger/distress signal.

The **linguistic pathway** (`app.inference.linguistic`) provides local transcription and soft text-emotion evidence. When attached to `InternalEvidence`, it participates in emotion fusion.

The **acoustic SER pathway** (`app.inference.acoustic_ser`) provides call-level mapped SER distributions. When attached, it participates in emotion fusion alongside linguistic + prosody.

### 5.6 Why this generalizes better than memorizing three calls

- Pretrained SER/AED models were trained on broad speech/event corpora, not the trial files.
- Rule thresholds are chosen with leave-one-call-out / grouped validation, not by fitting all three files then reporting that accuracy.
- Fusion is constrained by the contract’s independence rules, which reduces spurious correlations (loud ≠ upset; hiss ≠ office chatter).
- Confidence is calibrated to be low on ambiguous cases rather than overfit to the labeled examples.

---

## 6. Batch workflow

Matches section 7 of the trial contract.

### 6.1 Input shape

The evaluator uploads a folder or a ZIP archive:

```
evaluation_batch/
  call_001.wav
  call_002.mp3
  call_003.wav
  labels.csv
```

Audio files sit at the archive/folder root together with one CSV manifest. Each audio filename corresponds to one CSV row.

CSV columns:

- `name` — exact audio filename, including extension (required)
- `result_json` — expected JSON object when labels are included; may be empty or omitted from scoring input for an unlabeled hidden test set

The system uses `result_json` only for optional local scoring display. Hidden-set evaluation must still produce predictions when `result_json` is empty. Labels are never required to run inference.

### 6.2 Processing steps

1. Authenticated upload.
2. Persist the archive under `artifacts/batches/{batch_id}/` without renaming member files.
3. Locate the CSV (exactly one `.csv` at root; if multiple, prefer `labels.csv` then fail clearly if still ambiguous).
4. Parse CSV; require `name`.
5. Match `name` to root-level audio files.
6. Report:
   - missing files (CSV row, no audio)
   - unmatched files (audio, no CSV row)
   - unsupported/malformed files
7. Process each valid audio file independently.
8. A single bad file records an error for that `name` and does not abort the batch.
9. Batch status: `validating` → `running` → `completed` (completed may still contain per-file errors).
10. Results UI shows schema fields per original filename.
11. Download CSV/JSON preserves `name` and includes either `result_json` (prediction) or an error object.

### 6.3 Filename preservation

- Upload member name is stored as `original_filename`.
- Inference records, UI rows, and download rows all key off `original_filename`.
- Disk paths may be `artifacts/batches/{batch_id}/input/{original_filename}`.
- Normalized working copies may be written beside it as `{original_filename}.normalized.wav` and are never used as the public identity.

---

## 7. Privacy model

Production-call audio is confidential.

| Rule | Implementation |
|---|---|
| Default local/self-hosted processing | Models and FFmpeg run in the backend container |
| Do not upload audio to unapproved public services | Production provider set excludes hosted LLM/ASR APIs |
| Optional external APIs | Compile-time/config flag, off by default; documented in the technical memo with model name, pricing, retention, and whether audio leaves AutoAce-controlled infrastructure |
| Access control | Hosted dashboard requires login; artifacts not served without a session |
| Data retention | Uploads and predictions stay on the deployment volume. No third-party analytics on audio. |
| Secrets | Credentials and any optional API keys come from environment variables, never from the repo |
| Reproducibility without data leakage | Labeled trial audio is not committed if the files are confidential; they are mounted at runtime |

The three provided labeled calls are treated with the same confidentiality as hidden-set audio.

---

## 8. Persistence

SQLAlchemy models are dialect-agnostic. Default engine: SQLite file at `artifacts/app.db`.

### 8.1 Tables

**users**

- `id`, `username`, `password_hash`, `created_at`

**batches**

- `id` (UUID)
- `created_by`
- `status` (`uploaded` \| `validating` \| `running` \| `completed` \| `failed`)
- `original_archive_name`
- `created_at`, `started_at`, `finished_at`
- aggregate counts: `total_files`, `processed_files`, `failed_files`, `unmatched_files`

**batch_files**

- `id`
- `batch_id`
- `original_filename` (unique per batch)
- `stored_path`
- `status` (`pending` \| `running` \| `succeeded` \| `failed` \| `unmatched` \| `missing`)
- `error_code`, `error_message`
- `duration_seconds`
- `created_at`, `finished_at`

**predictions**

- `id`
- `batch_file_id`
- `original_filename`
- schema fields (`emotional_tone`, `emotional_intensity`, `background_noise_present`, `background_noise_type`, `background_noise_severity`, `audio_quality`, `speaker_overlap_present`, `long_silence_present`, `confidence`)
- `provider_name` / `pipeline_version`
- `raw_provider_outputs_json` (debug; not shown as the contract output)
- `created_at`

**inference_metrics**

- `id`
- `batch_file_id`
- `original_filename`
- stage timings in milliseconds (`decode_ms`, `features_ms`, `emotion_ms`, `noise_ms`, `quality_ms`, `overlap_ms`, `silence_ms`, `fusion_ms`, `total_ms`)
- `audio_seconds`
- `cpu_seconds`
- `estimated_cost_usd`
- `estimated_cost_per_audio_minute_usd`
- `created_at`

`result_json` from the input manifest is stored on `batch_files` when present, for optional comparison UI only. It is never used as the system prediction.

### 8.2 Why SQLite

The contract asks for SQLAlchemy-compatible persistence and production practicality, not a database cluster. SQLite keeps the Compose stack to two containers, is trivial to back up with the artifacts volume, and can be pointed at PostgreSQL later by changing the URL.

---

## 9. Experiment architecture

Experiments are first-class but offline. The serving path stays stable.

### 9.1 Rules against leakage

- Never report accuracy from a fit that included the same clip.
- Prefer leave-one-call-out when a “call” is the grouping unit; if multiple clips share a caller or source file, group on that ID.
- Do not tune thresholds on all three labeled calls and then present that number as validation.
- Do not use hidden-set audio for training, threshold search, or prompt crafting.
- Preprocessing artifacts (normalized copies, features) must be derived per clip with no statistics computed on the full labeled set unless those statistics are frozen from a prior, documented, non-test source.

### 9.2 Required comparison

At least two materially different approaches:

1. Acoustic features + lightweight/rules baseline
2. Local pretrained SER/AED + fusion

Optional third: external multimodal LLM, off by default, disclosed if used.

### 9.3 Metrics

Primary (per contract evaluation):

- Emotional tone: accuracy and macro F1
- Remaining fields: accuracy / exact-match, plus per-class where defined
- Confusion matrix for `emotional_tone`
- Calibration of `confidence` (reliability sketch, even if n is small)
- Cost per audio minute
- Latency per clip and per audio minute

n=3 makes per-class estimates noisy. The technical memo must say so and treat labeled-call metrics as calibration checks, not hidden-set performance.

### 9.4 Artifact layout

```
artifacts/experiments/{experiment_id}/
  config_snapshot.yaml
  predictions.json
  metrics.json
  confusion_matrix.csv
  notes.md
```

---

## 10. Model-provider interfaces

Every model component is a Protocol. The orchestrator depends only on these types. Implementations are registered by name in config (`providers.emotion: wav2vec2_ser`).

```python
class AudioClip(Protocol):
    original_filename: str
    samples: Any  # mono float32 waveform
    sample_rate: int
    duration_seconds: float

class EmotionAnalyzer(Protocol):
    name: str
    def analyze(self, clip: AudioClip, features: FeatureSet) -> EmotionPartial:
        # emotional_tone, emotional_intensity, distribution, confidence

class NoiseAnalyzer(Protocol):
    name: str
    def analyze(self, clip: AudioClip, features: FeatureSet) -> NoisePartial:
        # present, type, severity, confidence

class QualityAnalyzer(Protocol):
    name: str
    def analyze(self, clip: AudioClip, features: FeatureSet) -> QualityPartial:
        # audio_quality, confidence, reasons

class OverlapDetector(Protocol):
    name: str
    def detect(self, clip: AudioClip, features: FeatureSet) -> OverlapPartial:
        # speaker_overlap_present, confidence

class SilenceDetector(Protocol):
    name: str
    def detect(self, clip: AudioClip, features: FeatureSet) -> SilencePartial:
        # long_silence_present, longest_gap_seconds, confidence

class FusionEngine(Protocol):
    name: str
    def fuse(
        self,
        clip: AudioClip,
        features: FeatureSet,
        emotion: EmotionPartial,
        noise: NoisePartial,
        quality: QualityPartial,
        overlap: OverlapPartial,
        silence: SilencePartial,
    ) -> AnalysisResult:
        # exact contract schema + overall confidence
```

Swapping a provider is a config change plus a registered implementation. API, DB, and UI do not change.

---

## 11. Configuration model

`backend/app/config/default.yaml` holds all decision thresholds. Environment variables override secrets and deployment settings only.

Examples of values that **must** live in config:

- Canonical sample rate and decode settings
- SNR / noise-floor cutoffs for “meaningful” vs barely perceptible
- Noise severity bins
- Quality bins (clipping ratio, bandwidth, discontinuity rate, RMS floor)
- Overlap minimum concurrent-voiced duration
- Long-silence duration and speech duty-cycle floor
- Emotion label mapping from pretrained classes → contract enums
- Intensity bins
- Confidence temperature and floor/ceiling
- Worker concurrency
- Cost model: instance USD/hour, assumed CPU utilization
- Active provider names
- Max upload size and allowed extensions

Changing a threshold for an experiment is done by copying a config snapshot, not by editing analyzer source.

---

## 12. Deployment model

A successful submission is a hosted, testable system, not a local demo.

```
Internet
   -> HTTPS (host / reverse proxy)
       -> frontend (static)
       -> backend :8000
           -> SQLite + artifacts volume
           -> local model weights
           -> FFmpeg
```

Docker Compose services:

- `frontend` — nginx serving the Vite build and proxying `/api` to backend
- `backend` — FastAPI + uvicorn, FFmpeg, PyTorch CPU (GPU optional via compose override)

No Redis, no Kafka, no separate model server. One replica is enough for batch evaluation.

Hosting:

- Deploy to a single web-accessible VM that we control.
- Provide URL + login credentials.
- Keep the stack up through the evaluation period.
- Audio never leaves that VM on the default path.

Local development uses the same Compose file so the app is runnable after every phase.

---

## 13. Cost measurement strategy

The production path must cost ≤ **$0.003 per audio minute**.

### 13.1 What “cost” means here

Default inference uses local compute, so cost is the allocated host cost, not an API invoice:

```
estimated_cost_usd =
    (cpu_seconds / 3600) * instance_usd_per_hour * cpu_cost_factor
    + (optional_api_usd if an optional provider is enabled else 0)

estimated_cost_per_audio_minute_usd =
    estimated_cost_usd / max(audio_minutes, epsilon)
```

`instance_usd_per_hour` and `cpu_cost_factor` live in config. GPU hourly rate is used instead when CUDA is active.

### 13.2 Instrumentation

For every clip, record:

- wall time per stage
- process CPU time
- audio duration
- provider name / pipeline version
- estimated USD and USD per audio minute

Batch totals and p50/p95 per-minute cost are exposed on the batch detail payload and written into the cost analysis deliverable.

### 13.3 Why the default path is expected to clear the ceiling

$0.003 / minute is $0.18 / hour of audio. A modest 4-vCPU VM at roughly $0.05–$0.15 / hour that processes audio faster than real time is well under the cap. Hosted audio LLMs are likely to exceed either the cost cap, the privacy rule, or both, which is why they are not the production path.

### 13.4 Disclosure

If any optional paid API is enabled, the technical memo must include model name, pricing assumptions, retention policy, and whether customer audio leaves AutoAce-controlled infrastructure.

---

## 14. Latency measurement strategy

The contract requires runtime that is reasonable for production batch analysis, plus a measured or estimated report.

### 14.1 What is measured

Per clip, monotonic clocks around:

1. decode/normalize
2. feature extraction
3. each provider
4. fusion
5. persist
6. end-to-end

Also record `ms_per_audio_minute = total_ms / audio_minutes`.

### 14.2 Reporting

- Per-file latency in the results/metrics tables
- Batch p50 / p95 / mean
- Latency analysis document: methodology, hardware, ms/clip, ms/audio-minute, and whether GPU was used

### 14.3 Performance budget (guidance, not a hidden product requirement)

Target: faster than real time on CPU for typical call clips, with bounded concurrency so memory stays stable. This is an engineering target for practicality scoring, not an extra contract field.

---

## 15. API surface (minimal)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness |
| POST | `/api/auth/login` | Session login |
| POST | `/api/auth/logout` | End session |
| GET | `/api/auth/me` | Current user |
| POST | `/api/batches` | Upload ZIP or files |
| GET | `/api/batches/{id}` | Status, validation, progress |
| GET | `/api/batches/{id}/results` | Predictions and per-file errors |
| GET | `/api/batches/{id}/download?format=csv\|json` | Structured export |
| GET | `/api/metrics/summary` | Aggregate cost/latency |

Request and response bodies for predictions always use the contract schema. Downloads include `name` plus either prediction fields or an error.

---

## 16. Frontend information architecture

- **Login** — username, password, error state
- **New batch** — drag-and-drop ZIP or directory; show detected CSV and file count before submit
- **Batch detail** — progress bar; lists of missing, unmatched, failed, succeeded
- **Results** — one row per original filename; all nine contract fields; confidence; optional latency/cost columns
- **Download** — CSV and JSON
- No model-tuning UI. Operators change config in deployment, not in the browser.

---

## 17. Testing strategy

- Unit tests for schema invariants, CSV parsing, filename matching, threshold config loading
- Unit tests for quality/noise/emotion independence rules in fusion
- Tests that a corrupt file fails locally and the batch still completes
- Tests that download rows keep `original_filename`
- Smoke test: health endpoint and login
- Offline evaluation script for labeled calls (not used as the hidden-set score)

---

## 18. Deliverables mapped to this architecture

| Contract deliverable | Where it comes from |
|---|---|
| Hosted dashboard with login | Compose deploy + auth |
| Runnable repo with setup instructions | README + Docker |
| Batch upload workflow | Frontend + batch API + pipeline |
| Predictions for provided calls | Run labeled batch; export |
| Technical memo | `docs/technical_memo.md` (later phase) |
| Validation results / confusion matrix | `scripts/evaluate.py` + artifacts |
| Cost analysis | metrics table + `docs/cost_analysis.md` (later) |
| Latency analysis | metrics table + `docs/latency_analysis.md` (later) |
| Failure modes and next steps | technical memo |

---

## 19. What this architecture deliberately does not do

- It does not train a deep SER model on three files.
- It does not send audio to OpenAI/Gemini/etc. on the default path.
- It does not collapse emotion, quality, and noise into one classifier.
- It does not rename files to UUIDs in user-visible outputs.
- It does not introduce Kafka, Celery, Kubernetes, or a separate model microservice for a batch dashboard.
