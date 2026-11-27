#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/infra"

VOLUMES=0
for arg in "$@"; do
  case "$arg" in
    --volumes|-v)
      VOLUMES=1
      ;;
    -h|--help)
      echo "Usage: $0 [--volumes]"
      echo "  --volumes  also wipe Postgres / Qdrant / RustFS data"
      exit 0
      ;;
    *)
      echo "Unknown flag: $arg" >&2
      exit 1
      ;;
  esac
done

if [[ "$VOLUMES" == 1 ]]; then
  docker compose down -v --remove-orphans
else
  docker compose down --remove-orphans
fi
