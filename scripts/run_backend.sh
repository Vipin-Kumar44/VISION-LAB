#!/usr/bin/env bash
# Start the VisionLab API on http://127.0.0.1:8000  (run from anywhere)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/backend"
if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe; else PY=.venv/bin/python; fi
exec "$PY" -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
