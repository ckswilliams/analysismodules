#!/usr/bin/env bash
# Create a local virtualenv with all dependencies. Safe to run repeatedly.
# Usage: scripts/setup_dev.sh [venv-dir]
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${1:-.venv}"
[ -d "$VENV" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -r requirements-dev.txt
[ -f .env ] || { cp .env.example .env; echo "Created .env from .env.example"; }
echo "Dev environment ready. Activate with: source $VENV/bin/activate"
