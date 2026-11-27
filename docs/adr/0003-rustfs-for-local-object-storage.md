# ADR 0003: RustFS for local object storage

## Status

Accepted

## Context

MinIO removed public container images (Docker Hub gone; Quay anonymous pulls return 401). Local Compose could not start an object store.

## Decision

Use **RustFS** (`rustfs/rustfs:latest`) for local and k8s-stub S3. The app still talks boto3 path-style S3 (`S3_ENDPOINT`, keys, bucket). Production may use AWS S3 or R2 with the same client.

## Consequences

Console remains `:9001`; S3 API `:9000`. Health is `GET /health`. Existing MinIO volumes are not migrated — `./scripts/down.sh --volumes` then `./scripts/up.sh`.
