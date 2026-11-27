#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/infra"

GPU=0
OCR=0
PROD=0
for arg in "$@"; do
  case "$arg" in
    --gpu) GPU=1 ;;
    --ocr) OCR=1 ;;
    --prod) PROD=1 ;;
    -h|--help)
      echo "Usage: $0 [--gpu] [--ocr] [--prod]"
      echo "  --gpu   CUDA torch + NVIDIA device reservation"
      echo "  --ocr   Tesseract + YOLO extras in the image"
      echo "  --prod  also start the Nginx SPA on :80"
      exit 0
      ;;
    *)
      echo "Unknown flag: $arg" >&2
      echo "Usage: $0 [--gpu] [--ocr] [--prod]" >&2
      exit 1
      ;;
  esac
done

files=(-f docker-compose.yml)
if [[ "$GPU" == 1 ]]; then
  files+=(-f docker-compose.gpu.yml)
fi
if [[ "$OCR" == 1 ]]; then
  files+=(-f docker-compose.ocr.yml)
fi

profile=()
if [[ "$PROD" == 1 ]]; then
  profile=(--profile prod)
fi

docker compose "${files[@]}" "${profile[@]}" up -d --build
echo "Next: $ROOT/scripts/preflight.sh"
