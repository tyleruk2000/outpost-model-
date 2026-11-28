#!/usr/bin/env bash
# Start the lab: install what it needs, build the web app, and serve both from one
# server on http://127.0.0.1:8321 (or the port in PORT). Open that address yourself.
# Ctrl-C stops it.
#
# The data folder is MODELLAB_DATA if set (relative to where you run this), else
# the repository's `data` folder.
#
# Written for the bash 3.2 that macOS ships (and runs under a plain POSIX sh too):
# no `wait -n`, no arrays, no `[[ ]]`.
set -eu

root="$(cd "$(dirname "$0")/.." && pwd)"

# Say everything that is missing at once, with how to get it, before doing anything.
missing=""
if ! command -v uv >/dev/null 2>&1; then
  missing="$missing
  uv (runs the Python server): https://docs.astral.sh/uv/getting-started/installation/
     on a Mac: brew install uv"
fi
if ! command -v node >/dev/null 2>&1; then
  missing="$missing
  Node.js 22 or later (builds the web app): https://nodejs.org/
     on a Mac: brew install node"
fi
if ! command -v pnpm >/dev/null 2>&1; then
  missing="$missing
  pnpm (installs the web app's packages): https://pnpm.io/installation
     with Node.js installed: corepack enable pnpm   (or on a Mac: brew install pnpm)"
fi
if [ -n "$missing" ]; then
  echo "The lab needs these, which are not installed (or not on PATH):$missing" >&2
  echo "Install them, open a new terminal, and run this again." >&2
  exit 1
fi

# The server is started from here, so a relative MODELLAB_DATA already means a folder
# relative to where this was run; nothing below changes directory except in subshells.
port="${PORT:-8321}"

(cd "$root/server" && uv sync)
(cd "$root/web" && pnpm install)
# Built every time: it takes seconds, and the page served is then never out of date.
(cd "$root/web" && pnpm build)

echo
echo "Model lab: open http://127.0.0.1:$port   (Ctrl-C stops it)"
echo

# `exec`, so the server is this process: Ctrl-C reaches it directly and it stops
# cleanly (saving any run in progress), with no wrapper to forward the signal.
exec "$root/server/.venv/bin/python" -m modellab
