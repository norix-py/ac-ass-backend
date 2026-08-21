# AutoAce Backend (System D)

Public **API-only** repository for the AutoAce tone & background-noise analyzer.
Production inference is **System D** (full hybrid):

| Component | Setting |
|---|---|
| ASR | faster-whisper `base` / `int8` |
| Text emotion | `j-hartmann/emotion-english-distilroberta-base` |
| Acoustic SER | `superb/wav2vec2-base-superb-er` |
| Fusion | linguistic **0.25** / acoustic SER **0.55** / prosody **0.20** |
| Strict models | **true** (no silent fallback) |
| Speaker-aware + non-emotion | enabled |

This repo does **not** include a frontend. Point any SPA or mobile client at the API.

## Contract (exactly nine fields)

`emotional_tone`, `emotional_intensity`, `background_noise_present`,
`background_noise_type`, `background_noise_severity`, `audio_quality`,
`speaker_overlap_present`, `long_silence_present`, `confidence`

## Quick start (Docker)

```bash
cp .env.example .env
# Edit AUTOACE_CORS_ORIGINS to match your frontend origin(s)
# For production: set AUTOACE_APP_ENV=production, AUTH hash, SESSION_SECRET, COOKIE_SECURE=true

docker compose up --build -d
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/ready   # waits until ASR + text emotion + SER are loaded
```

First boot downloads model weights into the `ac_ass_backend_models` volume (can take several minutes).

### Production secrets

```bash
python3 scripts/hash_password.py          # prompts; prints bcrypt hash
openssl rand -hex 32                      # session secret (>=32 chars)
```

Set `AUTOACE_AUTH_PASSWORD_HASH` (escape `$` as `$$` in Compose `.env` files) and
`AUTOACE_SESSION_SECRET`. Do **not** set plaintext `AUTOACE_AUTH_PASSWORD` when
`AUTOACE_APP_ENV=production`.

## Connecting a frontend

### Recommended: same-origin reverse proxy

Put nginx/Caddy/API gateway in front so the browser talks to one host:

- `/` → your frontend static app  
- `/api`, `/health`, `/ready` → this backend (`backend:8000`)

Then cookies stay first-party (`SameSite=Lax`) and CORS can list that single HTTPS origin.

### Cross-origin SPA

1. Set `AUTOACE_CORS_ORIGINS` to the exact frontend origin(s), e.g. `https://app.example.com`
2. Frontend `fetch` / XHR must use `credentials: "include"`
3. Behind HTTPS set `AUTOACE_COOKIE_SECURE=true`
4. Prefer hosting API and UI on the same site (or parent domain) so session cookies work reliably

### Auth + batch API (cookie session)

| Method | Path | Notes |
|---|---|---|
| `POST` | `/api/auth/login` | JSON `{ "username", "password" }` → sets `autoace_session` HttpOnly cookie |
| `POST` | `/api/auth/logout` | Clears cookie |
| `GET` | `/api/auth/me` | Current user (401 if anonymous) |
| `GET` | `/api/auth/session` | `{ authenticated, username }` |
| `POST` | `/api/batches` | Create batch |
| `POST` | `/api/batches/{id}/upload` | Multipart ZIP (`file`) |
| `POST` | `/api/batches/{id}/validate` | Manifest + audio checks |
| `POST` | `/api/batches/{id}/start` | Async System D processing |
| `GET` | `/api/batches/{id}` | Status / progress |
| `GET` | `/api/batches/{id}/results` | Predictions |
| `GET` | `/api/batches/{id}/download?format=csv\|json` | Export |

Liveness: `GET /health`  
System D readiness: `GET /ready` (`asr_ready`, `semantic_ready`, `acoustic_ser_ready`)

OpenAPI (non-production): `http://127.0.0.1:8000/docs` when `AUTOACE_APP_ENV` ≠ `production`.

## Local Python (without Docker)

Python **3.12**, FFmpeg, then:

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
pip install -e "./backend[dev]"
pip install -r backend/requirements-prod-ml.txt   # System D ML stack

cp .env.example .env
uvicorn app.main:app --reload --app-dir backend --host 0.0.0.0 --port 8000
```

## Layout

```
backend/           FastAPI app, System D inference, Dockerfile
scripts/           hash_password.py
tests/             API / validation tests
docs/              Architecture, security, model-selection notes
docker-compose.yml Backend + persistent model/artifacts volumes
.env.example       System D + CORS/auth template
```

## Hardware notes

System D on CPU: prefer **4+ vCPU** and **16 GB+ RAM**. Smaller VMs work but inference is slower (especially long calls).

## License / privacy

Customer audio stays on the host running this API. Do not commit `.env`, password hashes used in production, or uploaded audio.
