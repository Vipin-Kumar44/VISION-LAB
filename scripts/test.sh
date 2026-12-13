#!/usr/bin/env bash
# Run every automated test (backend pytest + frontend vitest + type-check)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/backend"
if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe; else PY=.venv/bin/python; fi
"$PY" -m pytest -q
cd "$ROOT/frontend"
npx tsc --noEmit
npx vitest run
