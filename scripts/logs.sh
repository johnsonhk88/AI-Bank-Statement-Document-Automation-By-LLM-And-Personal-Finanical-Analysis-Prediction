#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/infra"

if [[ $# -eq 0 ]]; then
  exec docker compose logs -f backend worker
fi
exec docker compose logs -f "$@"
