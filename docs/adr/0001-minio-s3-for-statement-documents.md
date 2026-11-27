# ADR 0001: MinIO / S3 for statement document bytes

## Status

Accepted

## Context

Statement PDFs were written to a shared `data/uploads/` bind-mount. That only works when API and worker share a disk, and it cannot scale or move to Kubernetes without hostPath.

## Decision

Store PDF bytes in an S3-compatible bucket. Local and k8s use MinIO; production can point the same client at AWS S3 or R2. Postgres stores the object key `documents/{sha256}.pdf`. The bucket is private.

## Consequences

API and worker no longer share a filesystem for uploads. PyMuPDF/OCR download to a temp file. Tests use a local filesystem store. Operators must back up MinIO and Postgres separately.
