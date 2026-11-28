#!/usr/bin/env bash
# Start the lab for development:
#   the API server on http://127.0.0.1:8321, and
#   the web app on http://127.0.0.1:5173 (open this one; it forwards /api to the server).
# Ctrl-C stops both.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"

(cd "$root/server" && uv sync)
(cd "$root/web" && pnpm install)

# Stop whichever is still running when this script ends, however it ends.
trap 'trap - EXIT INT TERM; kill 0' EXIT INT TERM

(cd "$root/server" && exec uv run python -m modellab) &
(cd "$root/web" && exec pnpm dev) &

echo "Model lab: open http://127.0.0.1:5173"
# Return as soon as either stops, so a crash in one does not leave the other alone.
wait -n
