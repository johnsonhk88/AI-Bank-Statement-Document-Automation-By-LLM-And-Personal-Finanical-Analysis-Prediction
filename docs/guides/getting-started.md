# Getting started

One path from clone to a running BankAI stack using **`./scripts`**.

To run the same Compose services **without scripts**, use [manual-setup.md](manual-setup.md).

**Stores**

| Store | Holds |
|-------|--------|
| **RustFS** (`:9000`, console `:9001`) | Statement PDF bytes |
| **Postgres** | Upload registry, statements, transactions, analysis history |
| **Qdrant** | Redacted text for RAG (not the ledger) |
| **Redis** | Celery queue |

**Agents** (choose in **New analysis**): deterministic **pipeline**, **CrewAI**, or **Deep Agents**. All three share the same extract → redact → parse → verify pipeline. Hermes is still disabled.

## 1. Prerequisites

- Docker Engine + Compose v2
- Optional: Node 20+ for `./scripts/dev-frontend.sh`
- Optional: a local LLM (LM Studio `:1234`, Ollama, vLLM `:8001`, …)

## 2. Bootstrap and start

```bash
./scripts/setup.sh        # writes infra/.env, JWT secret; admin admin@bankai.local / changeme
./scripts/up.sh           # Postgres, Redis, Qdrant, RustFS, API :8000, worker
./scripts/preflight.sh    # health + login + sample PDF upload
```

| Script | Purpose |
|--------|---------|
| `./scripts/setup.sh` | Env file + JWT |
| `./scripts/up.sh` | Compose up (`--gpu`, `--ocr`, `--prod`) |
| `./scripts/preflight.sh` | Health + login + sample PDF |
| `./scripts/dev-frontend.sh` | Vite `:5173` |
| `./scripts/logs.sh` | Follow backend/worker |
| `./scripts/test.sh` | pytest + vitest |
| `./scripts/down.sh` | Stop (`--volumes` wipes data) |

Dev UI:

```bash
./scripts/dev-frontend.sh   # http://localhost:5173
```

Prod SPA on `:80`:

```bash
./scripts/up.sh --prod
```

GPU embeddings / CUDA torch:

```bash
./scripts/up.sh --gpu
```

YOLO + Tesseract image extras:

```bash
./scripts/up.sh --ocr
```

## 3. Login

- Email: `admin@bankai.local`
- Password: `changeme` (change `ADMIN_PASSWORD` in `infra/.env`)
- API docs: http://localhost:8000/api/docs
- RustFS console: http://localhost:9001

## 4. Run an analysis

1. Open **New analysis**
2. Upload a PDF (or `data/samples/Dummy-Bank-Statement.pdf`)
3. Pick **Pipeline**, **CrewAI**, or **Deep Agents**
4. Pick a live LLM if you want Q&A; pipeline extract still works without one
5. Submit; the worker writes `statements` + `transactions` in Postgres

## 5. Stop

```bash
./scripts/down.sh            # keep volumes
./scripts/down.sh --volumes  # wipe Postgres / Qdrant / RustFS
```

## Notes

- Do **not** put bcrypt hashes in `.env`. Leave `ADMIN_PASSWORD_HASH` empty; the API hashes `ADMIN_PASSWORD` on boot.
- Login uses **exactly** `ADMIN_EMAIL` / `ADMIN_PASSWORD` from `infra/.env`. If the password contains `$`, quote it: `ADMIN_PASSWORD='p$ss'`.
- If login is 401 after changing `.env`, restart the API: `cd infra && docker compose up -d backend` then `./scripts/preflight.sh`.
- BankAI API is `:8000`. Run vLLM on `:8001`.
- Back up **Postgres** (ledger) and **RustFS** (PDFs) separately.
- If you still have MinIO in `infra/.env`, set `S3_ENDPOINT=http://rustfs:9000` and run `./scripts/down.sh --volumes` then `./scripts/up.sh` (old MinIO volume does not migrate).
