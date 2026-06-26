#!/usr/bin/env bash
# Run the agent inside its own virtualenv -- no manual `activate` needed.
# Any args are forwarded to agent.py.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -x "$DIR/.venv/bin/python" ]]; then
  echo "No venv found. Create it first:" >&2
  echo "  python3 -m venv \"$DIR/.venv\" && \"$DIR/.venv/bin/pip\" install -r \"$DIR/requirements.txt\"" >&2
  exit 1
fi

exec "$DIR/.venv/bin/python" "$DIR/agent.py" "$@"
