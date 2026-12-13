#!/usr/bin/env bash
# Start the VisionLab web app on http://localhost:5173 (proxies /api to the backend)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/frontend"
exec npm run dev
