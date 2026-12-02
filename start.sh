#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"

if [ -x "$ROOT_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
else
    echo "ERROR: Python 3 is required."
    exit 1
fi

if [ ! -d "$ROOT_DIR/frontend/dist" ]; then
    echo "ERROR: Frontend production build not found."
    echo "Please run:"
    echo "  cd frontend"
    echo "  npm ci"
    echo "  npm run build"
    exit 1
fi

echo "=========================================="
echo "       DataPrep Intelligence"
echo "=========================================="
echo "Starting unified application..."
echo "URL: http://localhost:${PORT:-8000}"

cd "$BACKEND_DIR"

export PYTHONPATH="$BACKEND_DIR${PYTHONPATH:+:$PYTHONPATH}"

exec "$PYTHON_BIN" -m uvicorn app.main:app \
    --host "${HOST:-127.0.0.1}" \
    --port "${PORT:-8000}"
