#!/usr/bin/env bash
# Monorepo launcher for AI Tech Consultant (Tasks 1, 2, 3).
# Usage:
#   ./start.sh         -> start all built services in background, log to logs/
#   ./start.sh status  -> check running PIDs and /health endpoints
#   ./start.sh stop    -> stop background services started by this script

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$ROOT_DIR/logs"
mkdir -p "$LOG_DIR"

# Load root .env if it exists
if [ -f "$ROOT_DIR/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source <(tr -d '\r' < "$ROOT_DIR/.env")
  set +a
fi

TASK1_PORT="${TASK1_PORT:-8001}"
TASK2_PORT="${TASK2_PORT:-8002}"
TASK3_PORT="${TASK3_PORT:-8003}"

find_python() {
  if [ -x "$ROOT_DIR/.venv/Scripts/python.exe" ]; then
    echo "$ROOT_DIR/.venv/Scripts/python.exe"
  elif [ -x "$ROOT_DIR/.venv/bin/python" ]; then
    echo "$ROOT_DIR/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1 && python3 -c "import sys" >/dev/null 2>&1; then
    echo "python3"
  elif command -v python >/dev/null 2>&1 && python -c "import sys" >/dev/null 2>&1; then
    echo "python"
  elif command -v py >/dev/null 2>&1; then
    echo "py -3"
  else
    echo ""
  fi
}

stop_services() {
  for pidfile in "$LOG_DIR"/*.pid; do
    [ -e "$pidfile" ] || continue
    pid="$(cat "$pidfile")"
    name="$(basename "$pidfile" .pid)"
    if kill -0 "$pid" 2>/dev/null; then
      echo "Stopping $name (PID $pid)..."
      kill "$pid" 2>/dev/null || true
    fi
    rm -f "$pidfile"
  done
  echo "All tracked services stopped."
}

status_services() {
  for svc in "task1:$TASK1_PORT" "task2:$TASK2_PORT" "task3:$TASK3_PORT"; do
    name="${svc%%:*}"
    port="${svc##*:}"
    if curl -sf "http://localhost:$port/health" >/dev/null 2>&1; then
      echo "[UP]   $name on http://localhost:$port"
    else
      echo "[DOWN] $name on http://localhost:$port"
    fi
  done
}

case "${1:-start}" in
  stop)
    stop_services
    exit 0
    ;;
  status)
    status_services
    exit 0
    ;;
  start)
    ;;
  *)
    echo "Usage: ./start.sh [start|status|stop]"
    exit 1
    ;;
esac

PYTHON_BIN="$(find_python)"
if [ -z "$PYTHON_BIN" ]; then
  echo "ERROR: Python 3 not found. Install Python 3.11+ or create .venv first."
  exit 1
fi

echo "Using Python: $PYTHON_BIN"

# --- Start Task 1 (Knowledge Brain :8001) ---
if [ -f "$ROOT_DIR/task1-knowledge-brain/app/main.py" ]; then
  echo "Starting Task 1 (Knowledge Brain) on port $TASK1_PORT..."
  (
    cd "$ROOT_DIR/task1-knowledge-brain"
    nohup $PYTHON_BIN -m uvicorn app.main:app --host 127.0.0.1 --port "$TASK1_PORT" \
      > "$LOG_DIR/task1.log" 2>&1 &
    echo $! > "$LOG_DIR/task1.pid"
  )
fi

# --- Start Task 2 (Inbox Agent :8002, when implemented) ---
if [ -f "$ROOT_DIR/task2-inbox-agent/package.json" ]; then
  echo "Starting Task 2 (Inbox Agent) on port $TASK2_PORT..."
  (
    cd "$ROOT_DIR/task2-inbox-agent"
    nohup npm start > "$LOG_DIR/task2.log" 2>&1 &
    echo $! > "$LOG_DIR/task2.pid"
  )
fi

# --- Start Task 3 (Meeting-to-Scope :8003, when implemented) ---
if [ -f "$ROOT_DIR/task3-meeting-to-scope/app/main.py" ]; then
  echo "Starting Task 3 (Meeting-to-Scope) on port $TASK3_PORT..."
  (
    cd "$ROOT_DIR/task3-meeting-to-scope"
    nohup $PYTHON_BIN -m uvicorn app.main:app --host 127.0.0.1 --port "$TASK3_PORT" \
      > "$LOG_DIR/task3.log" 2>&1 &
    echo $! > "$LOG_DIR/task3.pid"
  )
fi

# Wait briefly for started services to respond on /health (up to ~8s)
for _ in $(seq 1 8); do
  all_ready=true
  for pidfile in "$LOG_DIR"/*.pid; do
    [ -e "$pidfile" ] || continue
    svc_name="$(basename "$pidfile" .pid)"
    case "$svc_name" in
      task1) svc_port="$TASK1_PORT" ;;
      task2) svc_port="$TASK2_PORT" ;;
      task3) svc_port="$TASK3_PORT" ;;
      *) continue ;;
    esac
    if ! curl -sf "http://localhost:$svc_port/health" >/dev/null 2>&1; then
      all_ready=false
    fi
  done
  $all_ready && break
  sleep 1
done

status_services
echo "Logs are in $LOG_DIR/. Run './start.sh stop' to stop all services."
