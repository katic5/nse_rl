#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_PYTHON="${SCRIPT_DIR}/backend/.venv/bin/python"
FRONTEND_DIR="${SCRIPT_DIR}/frontend"

if [[ ! -x "${BACKEND_PYTHON}" ]]; then
  echo "Error: backend virtual environment not found at ${BACKEND_PYTHON}" >&2
  echo "Create it with: python3 -m venv backend/.venv && backend/.venv/bin/pip install -r backend/requirements.txt" >&2
  exit 1
fi

if [[ ! -d "${FRONTEND_DIR}" ]]; then
  echo "Error: frontend directory not found at ${FRONTEND_DIR}" >&2
  exit 1
fi

if [[ ! -d "${FRONTEND_DIR}/node_modules" ]]; then
  echo "Installing frontend dependencies..."
  (cd "${FRONTEND_DIR}" && npm install)
fi

find_available_port() {
  local start_port="$1"
  local end_port="$2"
  "${BACKEND_PYTHON}" - "${start_port}" "${end_port}" << 'PYEOF'
import socket
import sys

start_port = int(sys.argv[1])
end_port = int(sys.argv[2])


def is_port_free(port: int) -> bool:
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.15)
                if probe.connect_ex((host, port)) == 0:
                    return False
        except OSError:
            pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", port))
            return True
    except OSError:
        return False


for candidate in range(start_port, end_port + 1):
    if is_port_free(candidate):
        print(candidate)
        sys.exit(0)

sys.exit(1)
PYEOF
}

if [[ -n "${BACKEND_PORT:-}" ]]; then
  SELECTED_BACKEND_PORT="${BACKEND_PORT}"
else
  if ! SELECTED_BACKEND_PORT="$(find_available_port 8000 8020)"; then
    echo "Error: no available backend port found in range 8000-8020." >&2
    exit 1
  fi
  if [[ "${SELECTED_BACKEND_PORT}" != "8000" ]]; then
    echo "Note: Port 8000 is already in use; starting FastAPI backend on port ${SELECTED_BACKEND_PORT}."
  fi
fi

if [[ -n "${FRONTEND_PORT:-}" ]]; then
  SELECTED_FRONTEND_PORT="${FRONTEND_PORT}"
else
  if ! SELECTED_FRONTEND_PORT="$(find_available_port 5173 5193)"; then
    echo "Error: no available frontend port found in range 5173-5193." >&2
    exit 1
  fi
  if [[ "${SELECTED_FRONTEND_PORT}" != "5173" ]]; then
    echo "Note: Port 5173 is already in use; starting Vite frontend on port ${SELECTED_FRONTEND_PORT}."
  fi
fi

export BACKEND_PORT="${SELECTED_BACKEND_PORT}"
export FRONTEND_PORT="${SELECTED_FRONTEND_PORT}"
export VITE_API_PROXY_TARGET="http://127.0.0.1:${BACKEND_PORT}"

BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
  if [[ -n "${FRONTEND_PID}" ]] && kill -0 "${FRONTEND_PID}" 2>/dev/null; then
    kill "${FRONTEND_PID}" 2>/dev/null || true
  fi
  if [[ -n "${BACKEND_PID}" ]] && kill -0 "${BACKEND_PID}" 2>/dev/null; then
    kill "${BACKEND_PID}" 2>/dev/null || true
  fi
}

trap cleanup EXIT INT TERM

echo "Starting FastAPI backend on http://127.0.0.1:${BACKEND_PORT} ..."
(
  cd "${SCRIPT_DIR}"
  exec "${BACKEND_PYTHON}" backend/run.py --host 127.0.0.1 --port "${BACKEND_PORT}"
) &
BACKEND_PID=$!

echo "Starting Vite frontend on http://localhost:${FRONTEND_PORT} (proxy -> ${VITE_API_PROXY_TARGET}) ..."
(
  cd "${FRONTEND_DIR}"
  exec npm run dev -- --host 127.0.0.1 --port "${FRONTEND_PORT}" --strictPort
) &
FRONTEND_PID=$!

echo ""
echo "NSE Chart Similarity App:"
echo "  Frontend: http://localhost:${FRONTEND_PORT}"
echo "  Backend:  http://127.0.0.1:${BACKEND_PORT}/docs"
echo "Press Ctrl+C to stop both servers."
echo ""

wait "${BACKEND_PID}" "${FRONTEND_PID}"
