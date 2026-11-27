# AI Bank Statement Automation with LLM & Personal Financial Analysis

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python)](https://www.python.org)
[![CrewAI](https://img.shields.io/badge/CrewAI-Agents-green?style=for-the-badge)](https://github.com/crewAIInc/crewAI)
[![LiteLLM](https://img.shields.io/badge/LiteLLM-Local%20%2B%20Cloud-orange?style=for-the-badge)](https://github.com/BerriAI/litellm)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

Upload bank-statement PDFs, ask a question, and get a Markdown report plus extracted transactions. The app is FastAPI + React, with CrewAI (via LiteLLM) for analysis, PostgreSQL, Redis, Qdrant, and MinIO (or cloud S3) for files.

**Full walkthrough:** [docs/guides/full-stack-app-guide.md](docs/guides/full-stack-app-guide.md) · **All guides:** [docs/README.md](docs/README.md)

---

## Quick start

This is the supported way to run the project.

### 1. Prerequisites

- Docker Engine + Docker Compose v2 (`docker compose`)
- Node.js 20+ (dev UI only; skip if you use the prod profile)
- Python 3.11+ (only for generating the admin hash / running host tests)
- Optional: an LLM — [LM Studio](https://lmstudio.ai/) on `:1234`, Ollama, or a cloud key (OpenAI / Gemini / OpenRouter / Groq)
- Optional: NVIDIA GPU + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) (embeddings). No GPU? Comment out the `deploy.resources` blocks under `backend` and `worker` in `infra/docker-compose.yml` or Compose may fail to start.

### 2. Clone

```bash
git clone https://github.com/johnsonhk88/AI-Bank-Statement-Document-Automation-By-LLM-And-Personal-Finanical-Analysis-Prediction.git
cd AI-Bank-Statement-Document-Automation-By-LLM-And-Personal-Finanical-Analysis-Prediction
```

### 3. Configure `infra/.env`

```bash
cp infra/.env.example infra/.env
```

Generate secrets and paste them into `infra/.env`:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
# → JWT_SECRET

python -c "from passlib.context import CryptContext; print(CryptContext(schemes=['bcrypt']).hash('your-password'))"
# or, without passlib:
python -c "import bcrypt; print(bcrypt.hashpw(b'your-password', bcrypt.gensalt()).decode())"
# → ADMIN_PASSWORD_HASH
```

**Docker Compose treats `$` as variable interpolation.** Escape every `$` in the bcrypt hash as `$$`:

```env
ADMIN_EMAIL=admin@bankai.local
ADMIN_PASSWORD_HASH=$$2b$$12$$...
JWT_SECRET=<the token you generated>
POSTGRES_PASSWORD=<a real password>
```

Leave MinIO settings as in the example for local object storage. Set at least one LLM key if you want analysis (LM Studio works with the default `LM_STUDIO_API_KEY=lm-studio` once the local server is running).

### 4. Start the stack (dev)

```bash
cd infra
docker compose up -d
```

Wait until health is green:

```bash
curl -s http://localhost:8000/api/health | python -m json.tool
# {"status":"ok","db":"ok","redis":"ok","qdrant":"ok","storage":"ok"}
```

In another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173**

Swagger: **http://localhost:8000/api/docs**

### 5. Use the app

1. Log in with `ADMIN_EMAIL` and the **plain** password you hashed (not the hash).
2. **New analysis** → drop one or more PDFs (or pick an already-uploaded statement).
3. Choose agent **CrewAI**, a reachable LLM, and a question (a default analysis prompt is filled in).
4. Submit. The batch page polls until each PDF is `succeeded` / `failed`.
5. Open a finished item for the Markdown report and transactions table.
6. **Dashboard** shows quarterly / annual totals from stored transactions.

Sample file: `data/samples/Dummy-Bank-Statement.pdf`

JWT lifetime is **15 minutes** — log in again if the UI bounces to `/login`.

### 6. Stop

```bash
cd infra
docker compose down          # keep Postgres / Qdrant / MinIO volumes
docker compose down -v       # wipe all data
```

### Prod profile (single origin on :80)

```bash
cd infra
DOCKER_BUILDKIT=1 docker compose --profile prod up -d --build
# http://localhost  (Nginx serves the SPA and proxies /api)
```

---

## Ports

| Port | Service |
|------|---------|
| `5173` | Vite UI (dev) |
| `80` | Nginx UI (prod profile) |
| `8000` | FastAPI (`/api/*`) |
| `5432` | PostgreSQL |
| `6379` | Redis |
| `6333` | Qdrant |
| `9000` | MinIO S3 API |
| `9001` | MinIO console (login = `S3_ACCESS_KEY` / `S3_SECRET_KEY`) |
| `3001` | Grafana (optional monitoring stack) |

BankAI FastAPI **owns :8000**. If you run vLLM, bind it to **:8001**.

---

## Object storage

Uploads always go through `POST /api/documents` (the browser never talks to the bucket).

| Where | `STORAGE_BACKEND` | What happens |
|-------|-------------------|--------------|
| Docker Compose (default) | `s3` | MinIO at `http://minio:9000`, bucket `bankai-uploads` |
| AWS S3 | `s3` | Empty `S3_ENDPOINT_URL`, `S3_FORCE_PATH_STYLE=false`, real bucket/keys. SSE-S3 on put. |
| R2 / GCS interop / remote MinIO | `s3` | Set `S3_ENDPOINT_URL`, usually `S3_FORCE_PATH_STYLE=true` |
| Pytest / host uvicorn | `local` | Files under `data/uploads/` |

Max PDF size: `MAX_UPLOAD_BYTES` (default 50 MB). Identical files are deduplicated by SHA-256.

---

## Local LLMs and GPU monitoring

BankAI does not start a GPU inference engine. Run one, then pick it under **New analysis**.

| Engine | Default URL | Provider id |
|--------|-------------|-------------|
| [vLLM](https://github.com/johnsonhk88/docker-vllm-serving-engine) | `http://127.0.0.1:8001/v1` | `vllm` |
| [SGLang](https://github.com/johnsonhk88/sglang-llm-inference-engine) | `http://127.0.0.1:30000/v1` | `sglang` |
| [Strata](https://github.com/johnsonhk88/strata-llm-inference-engine) | `http://127.0.0.1:8080/v1` | `strata` |
| LM Studio | `http://127.0.0.1:1234/v1` | `lm-studio` |
| Ollama | `http://127.0.0.1:11434` | `ollama` |

When an engine is up, `GET /api/llm-models` fills the dropdown from live `/v1/models`. Prefer **9B+** models and **16K–32K** context.

```bash
docker compose -f infra/monitoring/docker-compose.yml up -d
# Grafana http://localhost:3001  (admin/admin)  dashboard /d/bankai-local-llm
```

Details: [docs/guides/local-llm-and-monitoring.md](docs/guides/local-llm-and-monitoring.md)

---

## Tech stack

| Layer | Tech |
|-------|------|
| API | FastAPI, SQLAlchemy 2.0 (async), Alembic |
| UI | React 18, TypeScript, Vite 5, Tailwind |
| Agents | CrewAI (live); Deep Agents / Hermes adapters stubbed |
| LLM | LiteLLM → local engines and cloud providers |
| Files | MinIO or S3-compatible object storage |
| Data | PostgreSQL 16, Redis, Qdrant |
| Worker | Celery |

---

## Project structure

```text
├── backend/          FastAPI app (HTTP under /api/*), Celery worker, Alembic
├── frontend/         React SPA
├── infra/            docker-compose, Dockerfiles, .env.example, monitoring/
├── skills/           Canonical agent skills (edit here only)
├── agents/           Experimental harnesses (CrewAI / Deep Agents / Hermes)
├── data/samples/     Dummy-Bank-Statement.pdf
├── notebooks/        CrewAI / YOLO experiments
├── docs/guides/      Step-by-step guides
└── scripts/          sync_skills.py
```

Edit `skills/`, then `python scripts/sync_skills.py --apply`. The backend loads `skills/` directly.

---

## Tests

```bash
# Backend (from infra/, with the stack up)
docker compose exec backend python -m pytest app/tests/ -v

# Frontend
cd frontend && npm test
```

Host pytest defaults to `STORAGE_BACKEND=local`. See the [full-stack guide](docs/guides/full-stack-app-guide.md) for env vars and file lists.

---

## Experimental harnesses

CLI/notebook paths that share `data/` PDFs and `skills/`. They are **not** the SPA.

| Harness | Path | Start |
|---------|------|--------|
| Deep Agents (no LLM) | `agents/deep-agents/` | `python run_e2e.py --mode pipeline …` |
| CrewAI notebook | `notebooks/ai_agent_skills_dev.ipynb` | Jupyter after `pip install -r requirements.txt` |
| Hermes | `agents/hermes/` | Docker sandbox + Hermes CLI |

Guide: [docs/guides/multi-harness-agents-guide.md](docs/guides/multi-harness-agents-guide.md)

MCP tools over the running API: [docs/guides/mcp.md](docs/guides/mcp.md)

---

## Developer notes

- Compose commands assume **`cd infra`** so `infra/.env` is loaded.
- Service name is **`backend`**, not `api` (`docker compose logs -f backend`).
- `passlib` 1.7.4 needs `bcrypt<4.1` (already pinned in the image).
- Qdrant healthcheck uses `/proc/net/tcp` (image has no `curl`).
- Optional bind-mounts: `cp infra/docker-compose.override.example.yml infra/docker-compose.override.yml`

---

## Roadmap

- Wire Deep Agents and Hermes into the live API (CrewAI is the only enabled harness today)
- Multi-document collections / workspaces
- Kubernetes deployment

---

## License

Apache License 2.0.

Made for personal-finance automation in Hong Kong. Star the repo if it helps.
