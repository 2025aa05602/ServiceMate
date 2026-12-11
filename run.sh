#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

find_python() {
  local candidates=(".venv/bin/python" "venv/bin/python" "python3" "python3.10" "python3.11" "python3.12" "/opt/homebrew/bin/python3.11" "/opt/homebrew/bin/python3.10" "/opt/homebrew/bin/python3.12")
  for py in "${candidates[@]}"; do
    if [ -x "$py" ] || command -v "$py" >/dev/null 2>&1; then
      if "$py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
        echo "$py"
        return 0
      fi
    fi
  done
  echo "Error: Python 3.10+ is required." >&2
  return 1
}

usage() {
  cat <<'EOF'
ServiceMate Runner (macOS + BITS Prayogshala Python 3.10+)

Usage:
  ./run.sh cli [--mock] [--customer C001] Start interactive CLI
  ./run.sh test                           Run all unit & integration tests
  ./run.sh eval [--mock]                  Run 32-case evaluation & generate logs
  ./run.sh help                           Show this help
EOF
}

CMD="${1:-help}"
if [ $# -gt 0 ]; then
  shift
fi

export PYTHONPATH="$ROOT_DIR/src"

case "$CMD" in
  cli)
    PY="$(find_python)"
    exec "$PY" -m servicemate.cli "$@"
    ;;
  test)
    PY="$(find_python)"
    exec "$PY" -m unittest discover -s tests -v "$@"
    ;;
  eval)
    PY="$(find_python)"
    if [[ " $* " == *" --mock "* ]]; then
      exec "$PY" -m servicemate.evaluator --log logs/eval_executions.jsonl --out logs/eval_summary.json "$@"
    else
      exec "$PY" -m servicemate.evaluator --log logs/final_live_executions.jsonl --out logs/final_live_summary.json "$@"
    fi
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "Unknown command: $CMD" >&2
    usage
    exit 1
    ;;
esac
