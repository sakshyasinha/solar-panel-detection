#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -x "$ROOT_DIR/.venv-tf/Scripts/python.exe" ]]; then
  "$ROOT_DIR/.venv-tf/Scripts/python.exe" -m streamlit run "$ROOT_DIR/app.py" "$@"
  exit 0
fi

if [[ -x "$ROOT_DIR/.venv/Scripts/python.exe" ]]; then
  "$ROOT_DIR/.venv/Scripts/python.exe" -m streamlit run "$ROOT_DIR/app.py" "$@"
  exit 0
fi

echo "Could not find a project virtual environment." >&2
echo "Expected .venv-tf or .venv in the project root." >&2
exit 1
