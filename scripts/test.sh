#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

(
  cd "$ROOT/backend"
  PYTHONPATH=.:../skills python3 -m pytest app/tests -q
)
(
  cd "$ROOT/frontend"
  npm test
)
