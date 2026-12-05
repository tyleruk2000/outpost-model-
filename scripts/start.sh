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

# `CDPATH=`: with CDPATH set (common in shell dotfiles) `cd` would print the folder,
# and `root` would hold it twice.
root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"

# A port that cannot be used is said now, not after a minute of installing.
port="${PORT:-8321}"
case "$port" in
  # The digits listed, not a range: in some locales a range takes in other characters.
  "" | *[!0123456789]*) port_ok=no ;;
  *)
    # More than five digits is out of range, and too long for `[` to compare safely.
    if [ "${#port}" -gt 5 ] || [ "$port" -lt 1 ] || [ "$port" -gt 65535 ]; then port_ok=no; else port_ok=yes; fi
    ;;
esac
if [ "$port_ok" = no ]; then
  echo "PORT is set to '$PORT', which is not a port number." >&2
  echo "Set PORT to a whole number from 1 to 65535, or unset it to use 8321." >&2
  exit 1
fi

# Say everything that is missing at once, with how to get it, before doing anything.
missing=""
if ! command -v uv >/dev/null 2>&1; then
  missing="$missing
  uv (runs the Python server): https://docs.astral.sh/uv/getting-started/installation/
     on a Mac: brew install uv"
fi
if ! command -v node >/dev/null 2>&1; then
  missing="$missing
  Node.js (builds the web app; tested with version 24): https://nodejs.org/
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
(cd "$root/server" && uv sync)
(cd "$root/web" && pnpm install)
# Built every time: it takes seconds, and the page served is then never out of date.
(cd "$root/web" && pnpm build)

# The server reads MODELLAB_NETWORK, MODELLAB_BIND, MODELLAB_HOSTS and
# MODELLAB_ROOTS from this environment and prints its actual addresses.

# `exec`, so the server is this process: Ctrl-C reaches it directly and it stops
# cleanly (saving any run in progress), with no wrapper to forward the signal.
exec "$root/server/.venv/bin/python" -m modellab
