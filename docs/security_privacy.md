# Security & privacy — confidential production call audio

This document describes how AutoAce protects evaluator login, batch audio, and
prediction artifacts for a technical trial deployment.

## Threat model (trial scope)

- Single trusted evaluator (or small evaluator team) on a controlled deployment
- Confidential call audio must not leave the deployment environment by default
- No multi-tenant identity provider; simple configuration-backed login is enough

## Authentication

| Control | Behavior |
|---|---|
| Login required | Dashboard routes and all `/api/batches*` endpoints require a valid session |
| Password storage | Deployments set `AUTOACE_AUTH_PASSWORD_HASH` (bcrypt). Plaintext passwords are never stored in source control |
| Local bootstrap | Outside production only, `AUTOACE_AUTH_PASSWORD` may bootstrap an in-memory bcrypt hash for development/tests |
| Session | HMAC-signed `autoace_session` cookie: `HttpOnly`, `SameSite=Lax`, `Secure` in production (or when `AUTOACE_COOKIE_SECURE=true`) |
| Logout | `POST /api/auth/logout` clears the cookie with matching attributes |
| Downloads / audio | CSV, JSON, and audio streaming use the same session cookie |

Generate a hash (do not commit the password):

```bash
python scripts/hash_password.py
# export AUTOACE_AUTH_PASSWORD_HASH='$2b$12$...'
```

Production refuses to start when:

- `AUTOACE_SESSION_SECRET` is missing, default, or shorter than 32 characters
- `AUTOACE_AUTH_PASSWORD_HASH` is missing
- Plaintext `AUTOACE_AUTH_PASSWORD` is set
- CORS origins are empty or include `*`

## Models & data egress

| Question | Answer |
|---|---|
| Are models local? | **Yes in production.** System D runs faster-whisper, text-emotion, and acoustic SER **in the backend container** with weights under the `autoace_models` volume (`/models`) |
| Does customer audio leave the deployment? | **No.** Inference is local. Model **weight** downloads from official/HF repos are allowed during setup/first boot only |
| Does `/ready` expose paths? | **No.** ML readiness reports `asr_ready` / `semantic_ready` / `acoustic_ser_ready` without filesystem paths or secrets |
| Are predictions stored? | Contract fields only, in the local database |
| Third-party analytics on audio? | None |

If an operator enables an optional remote model, they must document model name, pricing, retention, and egress in the trial memo — that path is not the default production configuration.

## Protected surfaces

| Surface | Auth |
|---|---|
| `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/session` | Public |
| `GET /api/auth/me` | Session required |
| `/api/batches/**` including upload, results, CSV/JSON download, audio | Session required |
| `GET /health` | Public **liveness** (process up; ML may still be warming) |
| `GET /ready` | Public **readiness** (DB + System D providers when enabled; no paths/secrets) |

## Upload & archive hardening

- Only `.zip` uploads accepted; **magic bytes** (`PK\\x03\\x04` / empty / spanned) are checked — `Content-Type` is not trusted
- Upload filenames are reduced to a sanitized basename (no path segments, no control characters)
- ZIP members with `..`, absolute paths, drive prefixes, encryption, or symlink extraction are rejected
- Only **root-level** members are extracted into `artifacts/batches/{batch_id}/input/`
- Compressed and uncompressed sizes are capped by `AUTOACE_MAX_UPLOAD_MB`
- Extraction streams in chunks and aborts if a member exceeds the budget
- Nginx `client_max_body_size` is aligned with the upload budget

## Where audio lives

| Location | Contents |
|---|---|
| `artifacts/batches/{batch_id}/input/` | Extracted audio + `labels.csv` for analysis |
| `artifacts/batches/{batch_id}/upload.zip` | Original archive (removed after successful extract when `AUTOACE_DELETE_UPLOAD_ZIP_AFTER_EXTRACT=true`, default) |
| `artifacts/app.db` | Batch metadata and **prediction JSON only** (not raw audio bytes) |
| OS temp dirs (`autoace-decode-*`, `autoace-asr-*`) | Short-lived decode/ASR working files deleted when the temp context exits |

Absolute host paths are not returned in API JSON. Authenticated playback streams bytes without exposing storage paths.

## Retention & cleanup

| Setting | Default | Meaning |
|---|---|---|
| `AUTOACE_AUDIO_RETENTION_HOURS` | `72` | After this age (from completed/uploaded/created), on-disk audio and leftover ZIPs are purged. Predictions remain in the DB. `0` disables time-based purge |
| `AUTOACE_DELETE_UPLOAD_ZIP_AFTER_EXTRACT` | `true` | Delete `upload.zip` immediately after safe extract |
| `AUTOACE_CLEANUP_AUDIO_AFTER_BATCH` | `false` | When `true`, delete extracted audio as soon as a batch finishes (playback then unavailable) |
| `AUTOACE_PURGE_EXPIRED_BATCHES_ON_STARTUP` | `true` | Run retention purge during API startup |

Temporary FFmpeg/ASR directories are always cleaned via `tempfile.TemporaryDirectory`.

## Logging & privacy

By default (`AUTOACE_LOG_SENSITIVE_DEBUG=false`):

- Do **not** log raw transcripts
- Do **not** log audio bytes
- Do **not** log authentication secrets or password material
- Application errors log **error codes** (and request path), not full exception messages
- Batch file failures log a filename token (`sha256:…`) instead of the raw name

Set `AUTOACE_LOG_SENSITIVE_DEBUG=true` only for explicit, short-lived debugging on a controlled host.

## CORS & cookies

- Explicit origin allow-list via `AUTOACE_CORS_ORIGINS` (credentials enabled)
- Methods limited to `GET`, `POST`, `OPTIONS`
- Frontend uses `credentials: "include"`; cookies are never readable from JavaScript (`HttpOnly`)

## Operator checklist

1. Copy `.env.example` → `.env` (never commit `.env`)
2. Set a strong `AUTOACE_SESSION_SECRET` (≥32 chars)
3. Set `AUTOACE_AUTH_USERNAME` + `AUTOACE_AUTH_PASSWORD_HASH`
4. Set `AUTOACE_APP_ENV=production` and HTTPS termination so `Secure` cookies apply
5. Restrict `AUTOACE_CORS_ORIGINS` to the dashboard origin
6. Confirm retention hours match organizational policy
7. Keep `AUTOACE_LOG_SENSITIVE_DEBUG=false` unless actively debugging
8. Confirm `GET /ready` reports `asr_ready` / `semantic_ready` / `acoustic_ser_ready` before accepting evaluator traffic

## Git / build confidentiality audit (submission freeze)

Tracked-tree scan (`artifacts/submission_freeze/git_confidentiality_audit.json`):

| Item | Status |
|---|---|
| `call_001` / `call_002` / `call_003` audio | **Not tracked** (gitignored) |
| `labels.csv` | **Not tracked** |
| Raw audio extensions in git | **None** |
| `.env` / production secrets | **Not tracked** (only `.env.example`) |
| Upload ZIPs / model caches | **Not tracked** |
| Frontend production bundle secrets | **None found** (password/session/API-key pattern scan) |
| Placeholder bcrypt in `settings.worker_safe_dump` | Non-login validation stub only — **not** an evaluator password |

Never commit labeled audio, transcripts, evaluator passwords, or session secrets.
