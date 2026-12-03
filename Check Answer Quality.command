#!/bin/zsh
set -eu
cd -- "$(dirname "$0")"
trap 'echo "Pilot stopped or failed; saved results are preserved."; read -r "?Press Enter to close."' ZERR
echo "Testing installed 4B Instruct and 8B models: 16 trials. Avoid using the chatbot until finished."
caffeinate -i .venv/bin/python -m scripts.compare_local_models --app-prompt --baseline qwen3:4b-instruct-2507-q4_K_M --candidate qwen3:8b
read -r "?Pilot finished. Press Enter to close."
