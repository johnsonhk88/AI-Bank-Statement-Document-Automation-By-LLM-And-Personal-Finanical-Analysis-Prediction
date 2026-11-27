# ADR 0002: Postgres ledger for statements and transactions

## Status

Accepted

## Context

Analysis results lived as JSONB on `agent_run_items`. The dashboard re-loaded every blob in Python. Re-running the same PDF double-counted. There was no queryable statement history.

## Decision

Postgres is the system of record:

- `documents` — upload registry (object key, hash)
- `statements` — parsed period and balances (one per document)
- `transactions` — indexed ledger lines, upserted by fingerprint
- `agent_runs` / `agent_run_items` — analysis history (question, harness, report, stage log)

Qdrant holds redacted chunks for RAG only.

## Consequences

Analytics is SQL. Re-runs update the ledger instead of appending duplicates. Old JSONB snapshots may remain for debug but are not the live ledger.
