#!/usr/bin/env bash
# VisionLab one-shot setup for Git Bash (Windows) / Linux / macOS.
# Run from the project root:  bash scripts/setup.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.local/bin:$PATH"

echo "== 1/4 uv (installs Python 3.11 without admin rights) =="
if ! command -v uv >/dev/null 2>&1; then
  case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex" ;;
    *) curl -LsSf https://astral.sh/uv/install.sh | sh ;;
  esac
  export PATH="$HOME/.local/bin:$USERPROFILE/.local/bin:$PATH"
fi
uv --version

echo "== 2/4 Backend: Python 3.11 virtual environment =="
cd "$ROOT/backend"
uv venv --python 3.11 .venv
if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe; else PY=.venv/bin/python; fi
"$PY" --version
uv pip install --python "$PY" -r requirements.txt

"$PY" -c "import numpy,scipy,PIL,cv2,skimage,fastapi,torch,torchvision;print('backend imports OK, OpenCV',cv2.__version__,'torch',torch.__version__)"

echo "== 3/4 Node.js check =="
command -v node >/dev/null 2>&1 || { echo "Node.js missing: install LTS from https://nodejs.org then re-run."; exit 1; }
node --version; npm --version

echo "== 4/4 Frontend packages =="
cd "$ROOT/frontend"
npm install
echo "DONE. Backend: cd backend && .venv/Scripts/python -m uvicorn app.main:app --reload"
echo "      Frontend: cd frontend && npm run dev"
