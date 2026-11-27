# Full-Stack App — Setup, Run, and Use

Install, configure, run, and use BankAI (`backend/` + `frontend/` + `infra/`).

The short version is in the [root README](../../README.md). This page is the full walkthrough.

| Component | Path | Tech | Port |
|-----------|------|------|------|
| **Backend** | `backend/` | FastAPI + SQLAlchemy 2.0 + Alembic | `8000` |
| **Worker** | `backend/app/worker/` | Celery | — |
| **Frontend (dev)** | `frontend/` | React 18 + Vite 5 + Tailwind | `5173` |
| **Frontend (prod)** | `frontend/nginx.conf` | Nginx SPA + `/api` proxy | `80` |
| **Postgres** | compose | 16-alpine | `5432` |
| **Redis** | compose | 7-alpine | `6379` |
| **Qdrant** | compose | v1.13.4 | `6333` |
| **MinIO** | compose | S3-compatible uploads | `9000` (S3), `9001` (console) |

**Local LLMs + Grafana:** [local-llm-and-monitoring.md](local-llm-and-monitoring.md)  
**MCP stdio:** [mcp.md](mcp.md)  
**Experimental harnesses:** [multi-harness-agents-guide.md](multi-harness-agents-guide.md)

---

## 1. Prerequisites

### Required

- **Docker Engine** + **Docker Compose v2** (`docker compose`, not `docker-compose`)
- **Node.js 20+** if you run the Vite dev server (not needed for `--profile prod`)
- **Python 3.11+** to generate `ADMIN_PASSWORD_HASH` or run host tests
- Sample PDF: `data/samples/Dummy-Bank-Statement.pdf`

### Optional — LLM

LiteLLM needs **one** reachable provider for CrewAI analysis:

| Provider | What you need |
|----------|----------------|
| **LM Studio** (local, free) | App running on `:1234` with a model loaded. Compose reaches it via `host.docker.internal`. |
| **Ollama** (local, free) | e.g. `ollama pull llama3.2` |
| **vLLM / SGLang / Strata** | See [local-llm-and-monitoring.md](local-llm-and-monitoring.md). Do **not** bind them to `:8000`. |
| **OpenRouter / Gemini / OpenAI / Groq** | Set the matching `*_API_KEY` in `infra/.env` |

Prefer **9B+** models and **16K–32K** context.

### Optional — GPU

Compose requests NVIDIA devices on `backend` and `worker` (PyTorch embeddings).

- With a GPU: install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
- **Without a GPU:** comment out the `deploy.resources` blocks for `backend` and `worker` in `infra/docker-compose.yml`, or the services may not start.

---

## 2. Configuration

Always copy the template **next to compose** so `docker compose` loads it:

```bash
cp infra/.env.example infra/.env
```

### Secrets

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
# paste into JWT_SECRET

python -c "from passlib.context import CryptContext; print(CryptContext(schemes=['bcrypt']).hash('your-password'))"
# paste into ADMIN_PASSWORD_HASH
```

Without `passlib`:

```bash
python -c "import bcrypt; print(bcrypt.hashpw(b'your-password', bcrypt.gensalt()).decode())"
```

**Escape `$` as `$$` in `infra/.env`.** Compose interpolates `$VAR`. A bcrypt hash looks like `$2b$12$...`; write it as:

```env
ADMIN_EMAIL=admin@bankai.local
ADMIN_PASSWORD_HASH=$$2b$$12$$abcdefghijklmnopqrstuv
JWT_SECRET=...
POSTGRES_PASSWORD=choose-a-password
```

You log in with the **plain password** (`your-password`), not the hash.

### LLM keys

Keep `LM_STUDIO_API_KEY=lm-studio` for a local LM Studio server. Otherwise set `OPENROUTER_API_KEY`, `GOOGLE_API_KEY`, `OPENAI_API_KEY`, or `GROQ_API_KEY`.

Model catalog: `backend/config/llm_providers.yaml` (no DB migration when you edit it).

### Object storage (local MinIO is the default)

Leave these as in `.env.example` for Compose:

```env
STORAGE_BACKEND=s3
S3_ENDPOINT_URL=http://minio:9000
S3_BUCKET=bankai-uploads
S3_ACCESS_KEY=bankai
S3_SECRET_KEY=bankai-minio-dev
S3_FORCE_PATH_STYLE=true
```

`MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` must match the S3 access/secret keys.

**Cloud S3 / R2:** keep `STORAGE_BACKEND=s3`, set `S3_BUCKET` and credentials, and:

- AWS: empty `S3_ENDPOINT_URL`, `S3_FORCE_PATH_STYLE=false`
- R2 / GCS S3-interop / remote MinIO: set `S3_ENDPOINT_URL`, usually `S3_FORCE_PATH_STYLE=true`

Host pytest uses `STORAGE_BACKEND=local` (`data/uploads/`).

### Check required fields

```bash
grep -E '^(JWT_SECRET|ADMIN_PASSWORD_HASH|POSTGRES_PASSWORD)=' infra/.env
```

---

## 3. Ports

| Port | Service | When | Notes |
|------|---------|------|-------|
| `5432` | Postgres | always | |
| `6379` | Redis | always | Celery broker |
| `6333` | Qdrant | always | UI at http://localhost:6333/dashboard |
| `9000` | MinIO S3 | always | PDF objects |
| `9001` | MinIO console | always | http://localhost:9001 |
| `8000` | FastAPI | always | http://localhost:8000/api/docs |
| `5173` | Vite | dev | proxies `/api` → `http://localhost:8000` |
| `80` | Nginx | `--profile prod` | SPA + `/api` |
| `3001` | Grafana | monitoring compose | optional |

---

## 4. Run — development

From **`infra/`** (so `.env` is picked up):

```bash
cd infra
docker compose up -d
```

Wait for storage as well as the databases:

```bash
curl -s http://localhost:8000/api/health | python -m json.tool
# {"status":"ok","db":"ok","redis":"ok","qdrant":"ok","storage":"ok"}
```

Frontend (second terminal):

```bash
cd frontend
npm install
npm run dev
# http://localhost:5173
```

### What should be up

```bash
cd infra && docker compose ps
# postgres, redis, qdrant, minio: healthy
# minio-init: exited 0
# backend, worker: running
```

### Logs / stop / rebuild

```bash
cd infra
docker compose logs -f backend
docker compose logs -f worker
docker compose logs -f minio

docker compose down             # keep volumes
docker compose down -v          # wipe Postgres, Qdrant, MinIO
docker compose up -d --build    # rebuild the backend image
```

Optional live-reload of Python/skills: copy `infra/docker-compose.override.example.yml` to `infra/docker-compose.override.yml`.

---

## 5. Use the app

1. Open http://localhost:5173 (or http://localhost on the prod profile).
2. Sign in with `ADMIN_EMAIL` and your plain password.
3. You land on **Batches**. Click **New analysis**.
4. Drop PDFs (`.pdf` only, ≤ 50 MB). Re-uploading the same file shows a **deduped** badge.
   You can also tick statements already stored for your user.
5. Agent: **CrewAI** (Deep Agents / Hermes are listed as coming soon).
6. Model: pick a provider that is **available**. Unavailable rows show the probe error.
7. Question: a full-analysis prompt is pre-filled; edit if you want.
8. Submit. You are sent to the batch detail page, which polls about every 2 seconds.
9. When an item succeeds, expand it for the Markdown report and transactions.
10. **Dashboard** aggregates credits/debits from stored transactions (year / quarter).
11. **GPU monitor** (nav) opens Grafana on `:3001` if that stack is running.

If you sit idle past **15 minutes**, the JWT expires and the UI returns to `/login`.

---

## 6. Run — prod profile

Builds the SPA and serves it through Nginx on `:80` (no CORS).

```bash
cd infra
DOCKER_BUILDKIT=1 docker compose --profile prod up -d --build
# http://localhost
```

```bash
docker compose --profile prod ps
# same data services + frontend (Nginx)
docker compose --profile prod down
```

---

## 7. HTTP smoke test

Run these from the **repo root** (so the sample PDF path works). Stack must be up.

### 7.1 Login

```bash
TOKEN=$(curl -s -X POST http://localhost:8000/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"admin@bankai.local","password":"your-password"}' \
  | python -c "import sys,json; print(json.load(sys.stdin)['access_token'])")
echo "Token: ${TOKEN:0:20}..."
```

Empty token → email/password do not match `infra/.env` (or the hash was not `$$`-escaped and Compose stripped it).

### 7.2 Who am I

```bash
curl -s http://localhost:8000/api/auth/me \
  -H "Authorization: Bearer $TOKEN" | python -m json.tool
# {"id":"<uuid>","email":"admin@bankai.local","is_admin":true}
```

### 7.3 LLM catalog

```bash
curl -s http://localhost:8000/api/llm-models | python -m json.tool | head -40
```

### 7.4 Upload a PDF

```bash
DOC_RESP=$(curl -s -X POST http://localhost:8000/api/documents \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@data/samples/Dummy-Bank-Statement.pdf")
echo "$DOC_RESP" | python -m json.tool
DOC_ID=$(echo "$DOC_RESP" | python -c "import sys,json; print(json.load(sys.stdin)['id'])")
```

Upload the same file again → `"deduplicated": true` and the same id. Object storage is not written a second time.

### 7.5 Non-PDF is rejected

```bash
curl -s -o /tmp/bankai-upload.json -w "%{http_code}" -X POST http://localhost:8000/api/documents \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@/etc/hosts;filename=test.txt"
# 422
# {"error":{"code":"VALIDATION","message":"Only PDF files are accepted"}}
```

### 7.6 Start an analysis

Use a **available** provider/model from 7.3:

```bash
RUN_RESP=$(curl -s -X POST http://localhost:8000/api/agent-runs \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $TOKEN" \
  -d "{\"document_ids\":[\"$DOC_ID\"],\"agent\":\"crewai\",\"question\":\"What are the total debits?\",\"llm_provider_id\":\"lm-studio\",\"llm_model_id\":\"openai/qwen2.5-14b-instruct\"}")
echo "$RUN_RESP" | python -m json.tool
RUN_ID=$(echo "$RUN_RESP" | python -c "import sys,json; print(json.load(sys.stdin)['id'])")
```

### 7.7 Poll the batch

```bash
curl -s http://localhost:8000/api/agent-runs/$RUN_ID \
  -H "Authorization: Bearer $TOKEN" | python -m json.tool
# pending → running → succeeded | partial | failed
```

### 7.8 List / retry / delete

```bash
curl -s "http://localhost:8000/api/agent-runs?limit=5" \
  -H "Authorization: Bearer $TOKEN" | python -m json.tool

curl -s -X POST "http://localhost:8000/api/agent-runs/$RUN_ID/retry" \
  -H "Authorization: Bearer $TOKEN" | python -m json.tool
# 202 {"retried_item_ids":[...]}  or 422 if nothing failed

curl -s -X DELETE http://localhost:8000/api/agent-runs/$RUN_ID \
  -H "Authorization: Bearer $TOKEN" -w "%{http_code}\n"
# 204

curl -s -X DELETE http://localhost:8000/api/documents/$DOC_ID \
  -H "Authorization: Bearer $TOKEN" -w "%{http_code}\n"
# 204, or 409 if a run item is still pending/running
```

Soft-delete does **not** remove the object from MinIO/S3.

### 7.9 Health

```bash
curl -s http://localhost:8000/api/health | python -m json.tool
```

---

## 8. Object storage details

- Browser → API multipart → `PutObject` (or local disk). No presigned browser uploads.
- Object key: `uploads/<yyyy>/<mm>/<uuid>.pdf`
- Worker copies the object to a temp file (CrewAI/PyMuPDF need a path), then deletes the temp file.
- Download: `GET /api/documents/{id}/content` streams through the API (auth required).
- MinIO console: http://localhost:9001 with `S3_ACCESS_KEY` / `S3_SECRET_KEY`.

AWS puts use SSE-S3 (`AES256`). The cloud bucket is **not** auto-created — create it first. MinIO buckets are created by `minio-init` (and again by the API if the endpoint is set).

---

## 9. Testing — backend

`backend/app/tests/conftest.py` mocks `crewai`, `litellm`, `instructor`, and `langchain_*`. Most tests need no Postgres, Qdrant, or LLM. `STORAGE_BACKEND` defaults to `local`.

```bash
export POSTGRES_USER=test POSTGRES_PASSWORD=test POSTGRES_HOST=localhost
export JWT_SECRET=test-secret ADMIN_EMAIL=admin@test.com
export ADMIN_PASSWORD_HASH='$2b$12$EixZaYVK1fsbw1ZfbX3OXePaWxn96p36WQoeG6Lruj3vjPGga31lW'
# hash of "password" — test only
```

```bash
# inside the container
cd infra
docker compose exec backend python -m pytest app/tests/ -v

# on the host (venv with backend/requirements.txt)
cd backend
python -m pytest app/tests/ -v
```

| File | What it covers |
|------|----------------|
| `test_api_auth.py` | Login 401, `/me` shape |
| `test_api_documents.py` | Non-PDF / auth / size helper |
| `test_storage.py` | Local + S3 (moto) put/get/stream/dedup keys |
| `test_api_agent_runs.py` | Empty ids, unknown agent |
| `test_api_llm.py` | `/llm-models` providers |
| `test_crewai_adapter.py` | Adapter contract with mocked Crew |
| `test_worker_task.py` | pending → running → succeeded/failed/partial |

There is no `.[dev]` extra on `backend/pyproject.toml` — install `backend/requirements.txt`.

---

## 10. Testing — frontend

```bash
cd frontend
npm install
npm test              # vitest once
npm run test:watch
npm run lint
npm run build
```

| File | What it covers |
|------|----------------|
| `src/__tests__/AgentDropdown.test.tsx` | CrewAI enabled; others disabled |
| `src/__tests__/ModelDropdown.test.tsx` | Grouped models; unavailable reason |
| `src/__tests__/BatchItemCard.test.tsx` | Status variants, retry |
| `src/__tests__/useBatchPolling.test.ts` | Hook is a function |

---

## 11. Troubleshooting

### `ADMIN_EMAIL and ADMIN_PASSWORD_HASH must be set`

```bash
cd infra
docker compose logs backend | tail -30
```

Fix `infra/.env`, remember `$$` on the hash, then `docker compose down && docker compose up -d`.

Admin user is **seeded on first migration**. Changing the hash later does not update an existing row — wipe volumes (`docker compose down -v`) or update `users.password_hash` in Postgres.

### LM Studio unreachable from the container

`llm_providers.yaml` uses `http://host.docker.internal:1234/v1`. Compose already sets `extra_hosts: host.docker.internal:host-gateway` on `backend` and `worker`. Confirm LM Studio is listening on `0.0.0.0:1234`, not only localhost.

### `storage: down` on `/api/health`

```bash
cd infra
docker compose ps minio
docker compose logs minio-init
```

MinIO must be healthy; `S3_ACCESS_KEY` must match `MINIO_ROOT_USER`.

### Frontend (Vite) cannot reach the API

Vite proxies `/api` to **http://localhost:8000**. Check:

```bash
curl -s http://localhost:8000/api/health
cd infra && docker compose ps backend
```

### Port already in use

| Port | Typical fix |
|------|-------------|
| `5432` | Stop host Postgres, or remap in an override file |
| `6333` | Stop host Qdrant |
| `8000` | Stop the other process (do not put vLLM here) |
| `9000` / `9001` | Stop another MinIO |
| `5173` | Change `server.port` in `frontend/vite.config.ts` |
| `80` | Remap Nginx or run without `--profile prod` |

### Worker stuck on `pending`

```bash
cd infra
docker compose logs worker | tail -30
# "celery@… ready" is good
# "Cannot connect to redis://redis:6379/0" → wait for Redis healthy
```

No LLM configured → items go `failed` with an inference error, not `pending`.

### GPU / Compose fails on `deploy.resources`

Comment out both `deploy:` blocks in `infra/docker-compose.yml` if you have no NVIDIA runtime.

### Migrations

Startup runs `alembic upgrade head`. To retry:

```bash
cd infra
docker compose exec backend alembic -c alembic.ini current
docker compose exec backend alembic -c alembic.ini upgrade head
```

---

## 12. Cheat sheet

```bash
# --- Compose (from infra/) ---
docker compose ps
docker compose logs -f backend
docker compose logs -f worker
docker compose restart backend
docker compose down
docker compose down -v
docker compose up -d --build

# --- Alembic ---
docker compose exec backend alembic -c alembic.ini current
docker compose exec backend alembic -c alembic.ini upgrade head

# --- Tests ---
docker compose exec backend python -m pytest app/tests/ -v
cd frontend && npm test

# --- Health / docs ---
curl -s http://localhost:8000/api/health | python -m json.tool
# Swagger: http://localhost:8000/api/docs
# MinIO:  http://localhost:9001
```

---

## 13. References

- [docs/README.md](../README.md) — guide index
- [Root README](../../README.md)
- [Local LLMs + Grafana](local-llm-and-monitoring.md)
- [MCP stdio](mcp.md)
- [Multi-harness agents](multi-harness-agents-guide.md)
