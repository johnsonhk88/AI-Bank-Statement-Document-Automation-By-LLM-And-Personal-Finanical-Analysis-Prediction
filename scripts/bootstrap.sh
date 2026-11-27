#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -f infra/.env ]]; then
  cp infra/.env.example infra/.env
  echo "Created infra/.env from example"
else
  echo "infra/.env already exists"
fi

python3 - <<'PY'
from pathlib import Path
import re, secrets

path = Path("infra/.env")
text = path.read_text()

def set_if_placeholder(key, value, placeholders):
    global text
    m = re.search(rf"^{key}=(.*)$", text, re.M)
    if not m:
        text += f"\n{key}={value}\n"
        return
    current = m.group(1).strip()
    if current in placeholders or current == "":
        text = re.sub(rf"^{key}=.*$", f"{key}={value}", text, count=1, flags=re.M)

set_if_placeholder("JWT_SECRET", secrets.token_urlsafe(32), {"change-me-in-production"})
if "ADMIN_PASSWORD=" not in text:
    text += "\nADMIN_PASSWORD=changeme\n"
path.write_text(text)
print("JWT_SECRET ready. Default admin: admin@bankai.local / changeme")
print("Next: ./scripts/up.sh")
PY
