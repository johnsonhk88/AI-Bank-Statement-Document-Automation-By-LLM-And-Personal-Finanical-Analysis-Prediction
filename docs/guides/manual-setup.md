# Manual infrastructure and workflow setup

Use this if you do **not** want `./scripts/*.sh`. The script path is [getting-started.md](getting-started.md).

Run **all `docker compose` commands from `infra/`** so Compose loads `infra/.env`.

---

## 1. Prerequisites

- Docker Engine + Compose v2 (`docker compose`, not `docker-compose`)
- Optional: Node.js 20+ (Vite UI on the host)
- Optional: a local LLM (LM Studio `:1234`, Ollama, vLLM `:8001`, …)

---

## 2. Environment file

```bash
cp infra/.env.example infra/.env
```

Edit **`infra/.env` only** (not a `.env` at the repo root). Set at least:

```bash
JWT_SECRET=<long random string>
ADMIN_EMAIL=you@example.com
ADMIN_PASSWORD=a-real-password
ADMIN_PASSWORD_HASH=
```

- Leave `ADMIN_PASSWORD_HASH` **empty**. The API hashes `ADMIN_PASSWORD` on boot.
- If the password contains `$` or `#`, quote it: `ADMIN_PASSWORD='p$ss'`
- Generate a JWT secret:

```bash
python3 -c "import secrets; print(secrets.token_urlsafe(32))"
```

Optional LLM keys in the same file: `OPENAI_API_KEY`, `LM_STUDIO_API_KEY`, etc.

Object storage defaults (RustFS in Compose):

```bash
STORAGE_BACKEND=s3
S3_ENDPOINT=http://rustfs:9000
S3_ACCESS_KEY=bankai
S3_SECRET_KEY=bankai-s3-change-me
S3_BUCKET=bankai-statements
S3_PATH_STYLE=true
```

After **any** change to `infra/.env`, recreate the API (restart is not enough):

```bash
cd infra && docker compose up -d --force-recreate backend
```

---

## 3. Start infrastructure and API

```bash
cd infra
docker compose up -d --build
docker compose ps
```

You should see **healthy**: `postgres`, `redis`, `qdrant`, `rustfs`; **started**: `backend`, `worker`.

| Service | Role | Port |
|---------|------|------|
| `postgres` | Ledger (`statements`, `transactions`, users) | `5432` |
| `redis` | Celery broker | `6379` |
| `qdrant` | RAG vectors (redacted text) | `6333` |
| `rustfs` | S3 for PDF bytes | `9000` API, `9001` console |
| `backend` | FastAPI | `8000` |
| `worker` | Celery (pipeline / CrewAI / Deep Agents) | — |

Health:

```bash
curl -s http://localhost:8000/api/health | python3 -m json.tool
```

Expect `"status": "ok"` and `"ok"` for `db`, `redis`, `qdrant`, `object_store`.

Logs:

```bash
cd infra
docker compose logs -f backend worker
```

---

## 4. Login (API)

Path is **`/api/auth/login`**, not `/api/login`. Use the **same** email and password as `infra/.env`.

```bash
curl -sS -X POST http://localhost:8000/api/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"email":"you@example.com","password":"a-real-password"}'
```

Success includes `"access_token"`. Swagger: http://localhost:8000/api/docs  
RustFS console: http://localhost:9001 (`S3_ACCESS_KEY` / `S3_SECRET_KEY`).

---

## 5. Frontend (host Vite)

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. Vite proxies `/api` to **`http://127.0.0.1:8000`**. Do not use Docker hostnames `api` or `backend` on the host.

Log in with `ADMIN_EMAIL` / `ADMIN_PASSWORD` from `infra/.env`.

**New analysis:** upload a PDF, pick **Pipeline**, **CrewAI**, or **Deep Agents**, choose an LLM if you want Q&A, submit. The worker writes the Postgres ledger; PDFs stay in RustFS.

---

## 6. Optional Compose overlays

Still from `infra/`:

**GPU (CUDA torch + NVIDIA devices)**

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

**OCR / YOLO extras in the image**

```bash
docker compose -f docker-compose.yml -f docker-compose.ocr.yml up -d --build
```

**Prod SPA on `:80` (Nginx)**

```bash
docker compose --profile prod up -d --build
# http://localhost  — Nginx proxies /api to backend:8000 inside the network
```

**GPU metrics**

```bash
docker compose -f monitoring/docker-compose.yml up -d
# Grafana http://localhost:3001
```

---

## 7. Stop

```bash
cd infra
docker compose down                     # keep volumes
docker compose down -v --remove-orphans # wipe Postgres / Qdrant / RustFS + old minio/api/web containers
```

---

## 8. Workflow (what runs after upload)

1. Browser `POST /api/documents` → PDF to RustFS, row in `documents`
2. `POST /api/agent-runs` with `document_ids`, `agent` (`pipeline` \| `crewai` \| `deep-agents`), question, LLM ids
3. Celery worker: extract → redact → parse → verify → categorize → Qdrant → report
4. Upsert `statements` + `transactions` in Postgres
5. UI polls `GET /api/agent-runs/{id}`

---

## 9. Pitfalls

| Symptom | Cause | Fix |
|---------|--------|-----|
| Login 401 after editing `.env` | Container still has old env | `docker compose up -d --force-recreate backend` |
| Password stays `changeme` | Edited repo-root `.env`, or used `restart` | Edit **`infra/.env`**, then **recreate** backend |
| `EAI_AGAIN api` in Vite | Proxy to Docker hostname on the host | `vite.config.ts` → `http://127.0.0.1:8000`, restart Vite |
| `Not Found` on login curl | Wrong path | Use `/api/auth/login` |
| Email validation error on `.local` | Old image | Current API accepts `.local`; recreate backend |
| `object_store: down` | RustFS not healthy | `docker compose ps rustfs` and logs |

---

## 10. Tests (host)

```bash
cd backend && PYTHONPATH=.:../skills python3 -m pytest app/tests -q
cd frontend && npm test
```
