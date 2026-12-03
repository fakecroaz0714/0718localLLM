#!/bin/zsh
set -eu
cd -- "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
trap 'echo "Comparison stopped or failed. Existing results are preserved."; read -r "?Press Enter to close."' ZERR
[[ -x .venv/bin/python ]] || { echo "Python environment missing. Set up the application first."; exit 1; }
command -v ollama >/dev/null || { echo "Open Ollama and ensure its CLI is installed."; exit 1; }
curl -fsS --max-time 3 http://127.0.0.1:11434/api/version >/dev/null || { echo "Start the Ollama app first."; exit 1; }
echo "Downloading the candidate model (about 2.5 GB); the existing model is retained."
ollama pull qwen3:4b-instruct-2507-q4_K_M
echo "Keep the Mac awake and avoid asking questions in the app until this finishes."
if command -v caffeinate >/dev/null; then
  caffeinate -i .venv/bin/python -m scripts.compare_local_models
else
  .venv/bin/python -m scripts.compare_local_models
fi
read -r "?Comparison finished. Press Enter to close."
