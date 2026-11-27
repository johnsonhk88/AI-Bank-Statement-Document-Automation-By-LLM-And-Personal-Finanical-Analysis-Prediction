#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
API="${API_URL:-http://localhost:8000}"

if [[ -f "$ROOT/infra/.env" ]]; then
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ "$line" =~ ^[[:space:]]*# ]] && continue
    [[ "$line" =~ ^[[:space:]]*$ ]] && continue
    key="${line%%=*}"
    val="${line#*=}"
    val="${val%$'\r'}"
    val="${val#\"}"
    val="${val%\"}"
    val="${val#\'}"
    val="${val%\'}"
    case "$key" in
      ADMIN_EMAIL|ADMIN_PASSWORD|API_URL)
        export "$key=$val"
        ;;
    esac
  done < "$ROOT/infra/.env"
fi

echo "Waiting for $API/api/health ..."
for i in $(seq 1 60); do
  if curl -sf "$API/api/health" >/dev/null 2>&1; then
    curl -sf "$API/api/health" | python3 -m json.tool
    break
  fi
  if [[ "$i" -eq 60 ]]; then
    echo "API did not become healthy"
    exit 1
  fi
  sleep 2
done

EMAIL="${ADMIN_EMAIL:-admin@bankai.local}"
PASSWORD="${ADMIN_PASSWORD:-changeme}"
echo "Logging in as $EMAIL ..."

LOGIN_JSON="$(python3 -c "import json,sys; print(json.dumps({'email':sys.argv[1],'password':sys.argv[2]}))" "$EMAIL" "$PASSWORD")"
LOGIN_BODY="$(mktemp)"
HTTP="$(curl -sS -o "$LOGIN_BODY" -w "%{http_code}" -X POST "$API/api/auth/login" \
  -H "Content-Type: application/json" \
  -d "$LOGIN_JSON")" || true

if [[ "$HTTP" != "200" ]]; then
  echo "Login failed HTTP $HTTP"
  cat "$LOGIN_BODY"
  echo
  echo "preflight uses ADMIN_EMAIL / ADMIN_PASSWORD from infra/.env (default changeme)."
  echo "If Postgres still has an old admin hash: ./scripts/down.sh --volumes && ./scripts/up.sh"
  rm -f "$LOGIN_BODY"
  exit 1
fi

TOKEN="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('access_token') or '')" "$LOGIN_BODY")"
rm -f "$LOGIN_BODY"

if [[ -z "$TOKEN" ]]; then
  echo "Login HTTP 200 but no access_token in body"
  exit 1
fi
echo "Login ok"

PDF="$ROOT/data/samples/Dummy-Bank-Statement.pdf"
if [[ -f "$PDF" ]]; then
  curl -sf -X POST "$API/api/documents" \
    -H "Authorization: Bearer $TOKEN" \
    -F "file=@$PDF;type=application/pdf" \
    | python3 -m json.tool
  echo "Uploaded sample PDF"
fi

echo "Agents:"
curl -sf "$API/api/agents" -H "Authorization: Bearer $TOKEN" | python3 -m json.tool
echo "Smoke ok"
