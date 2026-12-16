#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${ROOT_DIR}/venv/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Error: Python virtualenv not found at ${PYTHON_BIN}"
  exit 1
fi

echo "Starting Underwater Object Detection FastAPI Backend on http://localhost:8000 ..."
(cd "${ROOT_DIR}" && "${PYTHON_BIN}" -m uvicorn app.backend.main:app --host 0.0.0.0 --port 8000) &
BACKEND_PID=$!

cleanup() {
  echo ""
  echo "Stopping backend (PID ${BACKEND_PID})..."
  kill "${BACKEND_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Starting React Dashboard on http://localhost:3000 ..."
cd "${ROOT_DIR}/app/frontend"
npm start
