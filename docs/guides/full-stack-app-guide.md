# Full-Stack App — HTTP smoke tests & pytest

**To start the stack, use [getting-started.md](getting-started.md)** (`./scripts/setup.sh` then `./scripts/up.sh`). This page is the curl cheat sheet and test map.

| Component | Path | Tech | Port |
|-----------|------|------|------|
| **Backend** | `backend/` | FastAPI async + SQLAlchemy 2.0 + Alembic | `8000` |
| **Worker** | `backend/app/worker/` | Celery (prefork) | — |
| **Frontend** | `frontend/` | React 18 + Vite 5 + Tailwind | `5173` (dev) |
| **Nginx** | `frontend/nginx.conf` | SPA + `/api/*` proxy | `80` (prod) |
| **Postgres** | compose | ledger | `5432` |
| **Redis** | compose | Celery | `6379` |
| **Qdrant** | compose | RAG | `6333` |
| **RustFS** | compose | PDF object store | `9000` / console `9001` |

**Getting started:** [getting-started.md](getting-started.md)
**Historical design snapshot:** [docs/specs/2026-07-25-full-stack-app-design.md](../specs/2026-07-25-full-stack-app-design.md)
**Local LLMs + Grafana:** [local-llm-and-monitoring.md](local-llm-and-monitoring.md)
**MCP stdio:** [mcp.md](mcp.md)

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

**Pipeline** extract works without an LLM. CrewAI / Deep Agents report refinement needs a reachable provider.

---

## 2. Configuration

Always copy the template **next to compose** so `docker compose` loads it:

```bash
./scripts/setup.sh
# Default admin: admin@bankai.local / changeme
# Optional: set LLM keys in infra/.env
```

Do **not** put bcrypt hashes in `.env`. The container hashes `ADMIN_PASSWORD`. Catalog: `backend/config/llm_providers.yaml`.

---

## 3. Service ports reference

| Port | Service | When visible | Notes |
|------|---------|-------------|-------|
| `5432` | Postgres | Always | Ledger |
| `6379` | Redis | Always | Celery broker |
| `6333` | Qdrant | Always | Dashboard `http://localhost:6333/dashboard` |
| `9000` | RustFS API | Always | PDFs |
| `9001` | RustFS console | Always | `http://localhost:9001` |
| `8000` | FastAPI | Always | Swagger `http://localhost:8000/api/docs` |
| `5173` | Vite | Dev script | `./scripts/dev-frontend.sh` |
| `80` | Nginx | `./scripts/up.sh --prod` | SPA + `/api/*` |

---

## 4. Run — development

```bash
./scripts/setup.sh
./scripts/up.sh
./scripts/preflight.sh
./scripts/dev-frontend.sh    # http://localhost:5173
```

Health should include Postgres, Redis, Qdrant, and **object_store** (RustFS):

```bash
curl -s http://localhost:8000/api/health | python -m json.tool
```

```bash
./scripts/logs.sh            # backend + worker
./scripts/logs.sh backend
./scripts/down.sh
./scripts/down.sh --volumes  # wipe Postgres / Qdrant / RustFS
```

---

## 3. Ports

| Port | Service | When | Notes |
|------|---------|------|-------|
| `5432` | Postgres | always | |
| `6379` | Redis | always | Celery broker |
| `6333` | Qdrant | always | UI at http://localhost:6333/dashboard |
| `9000` | RustFS S3 | always | PDF objects |
| `9001` | RustFS console | always | http://localhost:9001 |
| `8000` | FastAPI | always | http://localhost:8000/api/docs |
| `5173` | Vite | dev | proxies `/api` → `http://localhost:8000` |
| `80` | Nginx | `--profile prod` | SPA + `/api` |
| `3001` | Grafana | monitoring compose | optional |

---

## 4. Run — development

From **`infra/`** (so `.env` is picked up):

```bash
./scripts/up.sh --prod
# Open http://localhost
```

---

## 7. HTTP smoke test

Run these from the **repo root** (so the sample PDF path works). Stack must be up.

### 7.1 Login

```bash
TOKEN=$(curl -s -X POST http://localhost:8000/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"admin@bankai.local","password":"changeme"}' \
  | python -c "import sys,json; print(json.load(sys.stdin)['access_token'])")
echo "Token: ${TOKEN:0:20}..."
```

If this returns empty, check `ADMIN_EMAIL` / `ADMIN_PASSWORD` in `infra/.env` (default `changeme`).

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
  -d "{\"document_ids\":[\"$DOC_ID\"],\"agent\":\"pipeline\",\"question\":\"What are the total debits?\",\"llm_provider_id\":\"lm-studio\",\"llm_model_id\":\"openai/qwen2.5-14b-instruct\"}")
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

Soft-delete does **not** remove the object from RustFS/S3.

### 7.9 Health

```bash
curl -s http://localhost:8000/api/health | python -m json.tool
```

---

## 8. Object storage details

- Browser → API multipart → `PutObject` (or local disk). No presigned browser uploads.
- Object key: `documents/<sha256>.pdf`
- Worker copies the object to a temp file (PyMuPDF needs a path), then deletes the temp file.
- Download: `GET /api/documents/{id}/content` streams through the API (auth required).
- RustFS console: http://localhost:9001 with `S3_ACCESS_KEY` / `S3_SECRET_KEY`.
- The API creates the bucket on first put/health (`ensure_bucket`). No `mc` sidecar.

---

## 9. Testing — backend

`backend/app/tests/conftest.py` mocks `crewai`, `litellm`, `instructor`, and `langchain_*`. Most tests need no Postgres, Qdrant, or LLM. `STORAGE_BACKEND` defaults to `local`.

```bash
export POSTGRES_USER=test POSTGRES_PASSWORD=test POSTGRES_HOST=localhost
export JWT_SECRET=test-secret ADMIN_EMAIL=admin@test.com ADMIN_PASSWORD=changeme APP_ENV=test STORAGE_BACKEND=local
# The hash above is bcrypt('password') — safe for test-only use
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

### Test file reference

| File | What it tests |
|------|---------------|
| `src/__tests__/AgentDropdown.test.tsx` | Pipeline, CrewAI, Deep Agents enabled; Hermes disabled |
| `src/__tests__/ModelDropdown.test.tsx` | Renders grouped dropdown with mocked `useLLMModels`; disabled provider shown with reason |
| `src/__tests__/BatchItemCard.test.tsx` | Renders pending/running/succeeded/failed variants; expand toggles; retry callback |
| `src/__tests__/useBatchPolling.test.ts` | Hook exists and is a function (structural; full behavior test requires React Query provider) |

---

## 11. Troubleshooting

### Container won't start — admin password

Set **plain** `ADMIN_PASSWORD` in `infra/.env` (default `changeme`). Prod also requires `ADMIN_EMAIL`. Do not put bcrypt hashes in Compose `.env` (`$` interpolation).

```bash
./scripts/logs.sh backend | tail -20
./scripts/down.sh && ./scripts/up.sh
```

RustFS must be healthy; `S3_ACCESS_KEY` / `S3_SECRET_KEY` must match `RUSTFS_ACCESS_KEY` / `RUSTFS_SECRET_KEY`.

### Frontend (Vite) cannot reach the API

- **macOS / Windows:** Docker Desktop provides `host.docker.internal` automatically.
- **Linux:** Requires Docker 20.10+. If it doesn't resolve, add to `infra/docker-compose.yml`:

```yaml
services:
  backend:
    extra_hosts:
      - "host.docker.internal:host-gateway"
  worker:
    extra_hosts:
      - "host.docker.internal:host-gateway"
```

### Port conflicts

Ports already in use on the host:

| Conflict | Fix |
|----------|-----|
| `5432` (postgres) | `export POSTGRES_PORT=5433` in `.env`, or stop the host postgres |
| `6333` (qdrant) | Stop host Qdrant or remap in `docker-compose.override.yml` |
| `8000` (fastapi) | Stop host process or remap |
| `5173` (vite) | Change in `frontend/vite.config.ts` |
| `80` (nginx) | Requires root or remap in compose |

### Migrations not applied

The API container runs `alembic upgrade head` on startup. If it was skipped or the DB was recreated:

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
| `9000` / `9001` | Stop another object store |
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

To check current migration state:

```bash
docker compose exec backend alembic -c alembic.ini current
```

### Frontend can't reach API in dev

Host Vite (`./scripts/dev-frontend.sh`) proxies `/api` to `http://127.0.0.1:8000`. Do **not** use Docker hostnames `api` or `backend` on the host.

```bash
cd infra && docker compose ps backend
curl http://localhost:8000/api/health
```

If the proxy fails (`EAI_AGAIN api`), restart Vite after `frontend/vite.config.ts` points at `127.0.0.1:8000`.

### Qdrant data persists across restarts

The named volume `qdrant_data` survives `docker compose down`. To wipe Qdrant:

```bash
./scripts/down.sh --volumes   # wipes Postgres, Qdrant, RustFS
```

### Worker tasks stuck in "pending"

Check the worker is running and connected:

```bash
docker compose logs worker | tail -20
# Look for: "celery@<id> ready"
# Errors: "consumer: Cannot connect to redis://redis:6379/0" → redis not healthy yet
```

---

## 12. Cheat sheet

```bash
# --- Scripts ---
./scripts/up.sh
./scripts/up.sh --gpu --ocr --prod
./scripts/logs.sh
./scripts/logs.sh backend
./scripts/down.sh
./scripts/down.sh --volumes
./scripts/test.sh
./scripts/dev-frontend.sh

# --- Alembic ---
docker compose exec backend alembic -c alembic.ini current
docker compose exec backend alembic -c alembic.ini upgrade head

# --- Tests ---
docker compose exec backend python -m pytest app/tests/ -v
cd frontend && npm test

# --- Health / docs ---
curl -s http://localhost:8000/api/health | python -m json.tool
# Swagger: http://localhost:8000/api/docs
# RustFS: http://localhost:9001
```

---

## 13. References

- **Getting started:** [getting-started.md](./getting-started.md)
- **Full-stack app design spec (historical):** [docs/specs/2026-07-25-full-stack-app-design.md](../specs/2026-07-25-full-stack-app-design.md)
- **Multi-harness agents guide:** [docs/guides/multi-harness-agents-guide.md](./multi-harness-agents-guide.md) — using the experiment harnesses (Deep Agents, CrewAI notebook, Hermes)
- **Multi-harness agents design:** [docs/specs/2026-07-20-multi-harness-agents-design.md](../specs/2026-07-20-multi-harness-agents-design.md)
- **Root README roadmap:** [README.md](../../README.md#roadmap)
- **Local LLMs (vLLM / SGLang / Strata) + Grafana:** [local-llm-and-monitoring.md](./local-llm-and-monitoring.md)
- **MCP stdio server:** [mcp.md](./mcp.md)
