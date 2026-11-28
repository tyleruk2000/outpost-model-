#!/usr/bin/env bash
# Start the lab for development:
#   the API server on http://127.0.0.1:8321, and
#   the web app on http://127.0.0.1:5173 (open this one; it forwards /api to the server).
# Ctrl-C stops both, and so does either one stopping on its own.
#
# Written for the bash 3.2 that macOS ships (and runs under a plain POSIX sh too):
# no `wait -n`, no arrays, no `[[ ]]`.
set -eu

# `CDPATH=`: with CDPATH set (common in shell dotfiles) `cd` would print the folder,
# and `root` would hold it twice.
root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"

(cd "$root/server" && uv sync)
(cd "$root/web" && pnpm install)

server_pid=""
web_pid=""

stop() {
  trap - EXIT INT TERM
  # Either may already have stopped; that is fine.
  if [ -n "$server_pid" ]; then kill "$server_pid" 2>/dev/null || true; fi
  if [ -n "$web_pid" ]; then kill "$web_pid" 2>/dev/null || true; fi
  wait 2>/dev/null || true
}
trap stop EXIT
trap 'exit 130' INT TERM

# Each is started directly (not through `uv run` or `pnpm dev`), so the process id
# saved here is the server itself and stopping it needs no help from a wrapper.
(cd "$root/server" && exec .venv/bin/python -m modellab) &
server_pid=$!
(cd "$root/web" && exec node_modules/.bin/vite) &
web_pid=$!

echo "Model lab: open http://127.0.0.1:5173"

# Wait until either stops, so a crash in one does not leave the other running alone.
while kill -0 "$server_pid" 2>/dev/null && kill -0 "$web_pid" 2>/dev/null; do
  sleep 1
done
