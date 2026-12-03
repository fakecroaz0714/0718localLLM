#!/bin/zsh
set -eu
cd -- "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  echo "Create the Python environment first:"
  echo "python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  read -r "?Press Enter to close."
  exit 1
fi
mkdir -p .aeg_workspace
ollama_pid=""
server_pid=""
cleanup() {
  [[ -z "$server_pid" ]] || kill "$server_pid" 2>/dev/null || true
  [[ -z "$ollama_pid" ]] || kill "$ollama_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
if ! curl -fsS --max-time 2 http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
  if command -v ollama >/dev/null; then
    ollama serve >.aeg_workspace/ollama.log 2>&1 &
    ollama_pid=$!
  else
    echo "Ollama is not installed. Install it from https://ollama.com."
  fi
fi
.venv/bin/python -m src.application.server --port 8765 &
server_pid=$!
for attempt in {1..40}; do
  if ! kill -0 "$server_pid" 2>/dev/null; then
    echo "Application could not start. Check the error above."
    read -r "?Press Enter to close."
    exit 1
  fi
  if curl -fsS --max-time 2 http://127.0.0.1:8765/api/documents >/dev/null 2>&1; then
    open http://127.0.0.1:8765
    echo "AEG-RAG is ready. Keep this terminal open; press Ctrl+C to stop."
    wait "$server_pid"
    exit $?
  fi
  sleep 0.25
done
echo "Startup timed out. Check the output above."
read -r "?Press Enter to close."
exit 1
