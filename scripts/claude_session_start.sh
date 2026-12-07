#!/usr/bin/env bash
# SessionStart hook for Claude Code. Only does work in Claude Code on the web,
# where every session starts from a fresh container.
set -euo pipefail
[ "${CLAUDE_CODE_REMOTE:-}" = "true" ] || exit 0
cd "${CLAUDE_PROJECT_DIR:-$(dirname "$0")/..}"
scripts/setup_dev.sh .venv >/tmp/claude-setup.log 2>&1 || { tail -20 /tmp/claude-setup.log; exit 1; }
if [ -n "${CLAUDE_ENV_FILE:-}" ]; then
  {
    echo "export VIRTUAL_ENV=$PWD/.venv"
    echo "export PATH=$PWD/.venv/bin:\$PATH"
  } >> "$CLAUDE_ENV_FILE"
fi
