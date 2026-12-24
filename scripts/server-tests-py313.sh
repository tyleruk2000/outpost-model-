#!/usr/bin/env bash
# Run the server suite under Python 3.13, the version GitHub's gates use
# (.github/workflows/gates.yml), when this computer's own gates run a newer Python.
# Optional: the default gate is still `cd server && uv run pytest`.
#
#   scripts/server-tests-py313.sh --install             # once: downloads the 3.13 packages
#   scripts/server-tests-py313.sh                       # the whole server suite, offline
#   scripts/server-tests-py313.sh tests/test_hosts.py   # arguments go to pytest
#
# The 3.13 environment is kept outside the repository, in
# ${XDG_CACHE_HOME:-~/.cache}/modellab/server-py313, so the repository's own
# server/.venv is never touched. It is installed from server/uv.lock as it is
# (`--locked`: the lock file is never rewritten). Without --install nothing is downloaded:
# the packages must already be in uv's cache. Python 3.13 must already be installed:
# this script downloads no interpreter (`uv python install 3.13` does, if you choose).
#
# Written for the bash 3.2 that macOS ships.
set -eu

root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
env_dir="${XDG_CACHE_HOME:-$HOME/.cache}/modellab/server-py313"

case "$env_dir" in
  "$root" | "$root"/*)
    echo "The Python 3.13 environment must be outside the repository, not $env_dir." >&2
    exit 2
    ;;
esac

if ! uv python find --no-python-downloads 3.13 >/dev/null 2>&1; then
  echo "Python 3.13 is not installed. Install it (for example: uv python install 3.13), then run this again." >&2
  exit 2
fi

cd "$root/server"
export UV_PROJECT_ENVIRONMENT="$env_dir"
if [ "${1:-}" = "--install" ]; then
  shift
  uv sync --locked --python 3.13 --no-python-downloads
elif ! uv sync --locked --offline --python 3.13 --no-python-downloads; then
  echo "The server's packages for Python 3.13 are not all in uv's cache, and this script downloads" >&2
  echo "nothing unless asked. Run scripts/server-tests-py313.sh --install once, then run this again." >&2
  exit 2
fi
exec uv run --locked --offline --no-sync --python 3.13 --no-python-downloads pytest "$@"
