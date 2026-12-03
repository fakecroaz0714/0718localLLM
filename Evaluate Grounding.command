#!/bin/zsh
set -eu
cd -- "$(dirname "$0")"
trap 'echo "Evaluation stopped or failed. Completed results are preserved."; read -r "?Press Enter to close."' ZERR
echo "Running 48 source-grounded development trials across blockchain, English and grammar."
echo "Avoid using the chatbot during evaluation. Human grading is required."
HF_HUB_OFFLINE=1 caffeinate -i .venv/bin/python -m scripts.run_app_quality --verify
read -r "?Evaluation finished. Press Enter to close."
