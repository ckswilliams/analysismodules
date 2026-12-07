#!/usr/bin/env bash
# Create a local virtualenv with all dependencies. Safe to run repeatedly.
# Usage: scripts/setup_dev.sh [venv-dir]   (PYTHON=/path/to/python to choose the interpreter)
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${1:-.venv}"
# Use $PYTHON if set, else the active conda env's python, else python3 on PATH.
if [ -z "${PYTHON:-}" ]; then
  if [ -n "${CONDA_PREFIX:-}" ] && [ -x "$CONDA_PREFIX/bin/python" ]; then
    PYTHON="$CONDA_PREFIX/bin/python"
  else
    PYTHON=python3
  fi
fi
if ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
  echo "Python 3.12 or newer is needed; $PYTHON is $("$PYTHON" -V 2>&1)." >&2
  echo "Activate a newer env (e.g. conda create -n imgtlbx python=3.13) or set PYTHON=/path/to/python." >&2
  exit 1
fi
if [ -x "$VENV/bin/python" ] && ! "$VENV/bin/python" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
  echo "Existing $VENV uses an older Python; recreating it." >&2
  rm -rf "$VENV"
fi
[ -d "$VENV" ] || "$PYTHON" -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -r requirements-dev.txt
[ -f .env ] || { cp .env.example .env; echo "Created .env from .env.example"; }
echo "Dev environment ready. Activate with: source $VENV/bin/activate"
